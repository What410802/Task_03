#include <ceres/ceres.h>
#include <ceres/types.h>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
// #include <numeric>

// -------------------------- 1. 轨迹提取工具函数 --------------------------
/**
 * @brief 从视频中提取弹丸的时间-坐标数据（处理OpenCV图像坐标与物理坐标转换）
 * @param video_path 视频路径（../resources/video.mp4）
 * @param t_data 输出：每帧对应的时间（Δt = 帧索引 / 帧率，单位：s）
 * @param x_data 输出：弹丸每帧的x坐标（物理坐标系，水平向右）
 * @param y_data 输出：弹丸每帧的y坐标（物理坐标系，竖直向上，已反转OpenCV的y轴）
 * @return 提取成功返回true，失败返回false
 */
bool ExtractTrajectory(const std::string& video_path,
					   std::vector<double>& t_data,
					   std::vector<double>& x_data,
					   std::vector<double>& y_data) {
	// 1. 打开视频
	cv::VideoCapture cap(video_path);
	if (!cap.isOpened()) {
		LOG(ERROR) << "Failed to open video file: " << video_path;
		return false;
	}

	// 视频参数（帧率固定为60，任务给定）
	const double fps = 60.0;
	const double frame_interval = 1.0 / fps; // 每帧时间间隔（s）
	const int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
	const int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
	LOG(INFO) << "Video info: " << frame_width << "x" << frame_height << ", " << fps << " FPS";

	// 2. 逐帧提取弹丸坐标（假设弹丸为高对比度目标，如白色弹丸+深色背景）
	cv::Mat frame, gray, blurred, thresh;
	int frame_idx = 0;
	while (cap.read(frame)) {
		// 步骤1：图像预处理（降噪+增强对比度）
		cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);       // 转灰度图
		cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5); // 高斯降噪（减少小噪声）
		// 自适应阈值分割（应对光照变化，提取弹丸轮廓）
		cv::adaptiveThreshold(blurred, thresh, 255, 
							  cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
							  cv::THRESH_BINARY_INV, 11, 2);

		// 步骤2：轮廓检测（筛选弹丸轮廓）
		std::vector<std::vector<cv::Point>> contours;
		std::vector<cv::Vec4i> hierarchy;
		cv::findContours(thresh, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

		// 步骤3：筛选弹丸（基于轮廓面积和圆度，排除背景噪声）
		bool found_projectile = false;
		for (const auto& contour : contours) {
			double area = cv::contourArea(contour);
			// 轮廓面积过滤（需根据实际弹丸大小调整，此处设10~1000像素）
			if (area < 10 || area > 1000) continue;

			// 圆度过滤（弹丸近似圆形，圆度=4πA/L²，越接近1越圆）
			double perimeter = cv::arcLength(contour, true);
			double circularity = (4 * M_PI * area) / (perimeter * perimeter + 1e-6); // 加小值避免除零
			if (circularity < 0.5) continue; // 只保留圆度较高的轮廓

			// 步骤4：计算弹丸中心（矩心）
			cv::Moments mom = cv::moments(contour);
			double x = mom.m10 / mom.m00; // 图像x坐标（水平向右，无需转换）
			double y = mom.m01 / mom.m00; // 图像y坐标（竖直向下，需反转）

			// 转换为物理坐标系（y轴向上）
			double y_phys = frame_height - y;

			// 保存数据
			t_data.push_back(frame_idx * frame_interval);
			x_data.push_back(x);
			y_data.push_back(y_phys);
			found_projectile = true;
			break; // 假设一帧只有一个弹丸
		}

		// 若某帧未检测到弹丸，跳过（避免污染数据）
		if (!found_projectile) {
			LOG(WARNING) << "Projectile not found in frame " << frame_idx;
		}

		frame_idx++;
	}

	// 3. 数据有效性检查
	cap.release();
	if (t_data.empty()) {
		LOG(ERROR) << "No trajectory data extracted from video!";
		return false;
	}
	LOG(INFO) << "Successfully extracted " << t_data.size() << " valid frames";
	return true;
}

// -------------------------- 2. Ceres残差模型 --------------------------
/**
 * @brief 弹丸轨迹残差函数（基于任务给定的弹道模型）
 * 模型公式（t0=0，Δt=t）：
 * x(t) = x0 + (vx0 / k) * (1 - e^(-kΔt))
 * y(t) = y0 + (vy0 + g/k) * (1 - e^(-kΔt)) - (g/k) * Δt
 * 优化参数：params[0] = vx0（初始x方向速度，px/s）
 *          params[1] = vy0（初始y方向速度，px/s）
 *          params[2] = g（重力加速度，px/s²，范围100~1000）
 *          params[3] = k（阻力系数，1/s，范围0.01~1）
 * 固定参数：x0, y0（初始位置，从第一帧提取）
 */
struct TrajectoryResidual {
	TrajectoryResidual(double t, double x_obs, double y_obs, double x0, double y0)
		: t_(t), x_obs_(x_obs), y_obs_(y_obs), x0_(x0), y0_(y0) {}

	// 模板函数：支持Ceres自动求导（T为Jet类型或double）
	template <typename T>
	bool operator()(const T* const params, T* residual) const {
		// 解包优化参数
		const T vx0 = params[0];
		const T vy0 = params[1];
		const T g = params[2];
		const T k = params[3];
		const T dt = T(t_); // Δt = t（t0=0）

		// 计算模型预测值（使用Ceres的模板exp函数，支持自动求导）
		const T exp_term = ceres::exp(-k * dt);
		const T x_pred = x0_ + (vx0 / k) * (T(1.0) - exp_term);
		const T y_pred = y0_ + (vy0 + g / k) * (T(1.0) - exp_term) - (g / k) * dt;

		// 残差 = 观测值 - 预测值（最小二乘优化目标：残差平方和最小）
		residual[0] = x_obs_ - x_pred; // x方向残差
		residual[1] = y_obs_ - y_pred; // y方向残差

		return true;
	}

private:
	const double t_;       // 观测时间（Δt）
	const double x_obs_;   // x方向观测值（物理坐标）
	const double y_obs_;   // y方向观测值（物理坐标）
	const double x0_;      // 初始x位置（固定，第一帧x）
	const double y0_;      // 初始y位置（固定，第一帧y）
};

// -------------------------- 3. 主函数（优化流程） --------------------------
int main(int argc, char** argv) {
	// 1. 初始化Google Log（Ceres依赖）
	google::InitGoogleLogging(argv[0]);
	FLAGS_logtostderr = 1; // 日志输出到控制台（便于调试）

	// 2. 提取视频轨迹数据
	const std::string video_path = "../resources/video.mp4"; // 视频路径（相对工程根目录）
	std::vector<double> t_data, x_data, y_data;
	if (!ExtractTrajectory(video_path, t_data, x_data, y_data)) {
		LOG(FATAL) << "Trajectory extraction failed. Exiting...";
		return -1;
	}

	// 3. 固定初始位置（t=0时的坐标，从第一帧提取）
	const double x0 = x_data[0];
	const double y0 = y_data[0];
	LOG(INFO) << "Initial position (x0, y0): (" << x0 << ", " << y0 << ") px";

	// 4. 初始化优化参数（初始值需在合理范围，避免不收敛）
	double params[4] = {
		500.0,  // params[0]: vx0（初始x速度，假设500 px/s，可根据视频调整）
		500.0,  // params[1]: vy0（初始y速度，假设500 px/s）
		500.0,  // params[2]: g（初始重力，中间值500 px/s²）
		0.5     // params[3]: k（初始阻力，中间值0.5 1/s）
	};

	// 5. 构建Ceres优化问题
	ceres::Problem problem;
	const int num_frames = t_data.size();
	for (int i = 0; i < num_frames; ++i) {
		// 为每帧数据添加残差块（2维残差：x+y，4维参数：vx0/vy0/g/k）
		ceres::CostFunction* cost_function =
			new ceres::AutoDiffCostFunction<TrajectoryResidual, 2, 4>(
				new TrajectoryResidual(t_data[i], x_data[i], y_data[i], x0, y0)
			);

		// 添加鲁棒核函数（HuberLoss）：抑制异常值（如检测误差）的影响
		ceres::LossFunction* loss_function = new ceres::HuberLoss(1.0);

		// 将残差块加入问题（参数指针需指向params数组）
		problem.AddResidualBlock(cost_function, loss_function, params);
	}

	// 6. 设置参数上下界（任务指定g和k的范围）
	// g: 100 ~ 1000 px/s²（params[2]）
	problem.SetParameterLowerBound(params, 2, 100.0);
	problem.SetParameterUpperBound(params, 2, 1000.0);
	// k: 0.01 ~ 1 1/s（params[3]）
	problem.SetParameterLowerBound(params, 3, 0.01);
	problem.SetParameterUpperBound(params, 3, 1.0);
	// vx0/vy0无范围限制（物理上为正，由数据自动约束）

	// 7. 配置求解器（平衡效率与精度）
	ceres::Solver::Options options;
	options.linear_solver_type
	//  = ceres::DENSE_QR; // 小规模问题用DENSE_QR（快速稳定）
	 = ceres::SPARSE_SCHUR;
	options.minimizer_progress_to_stdout = true;  // 打印优化过程
	options.max_num_iterations = 1000;            // 最大迭代次数（确保收敛）
	options.function_tolerance = 1e-8;            // 函数误差容忍度（高精度）
	options.gradient_tolerance = 1e-10;           // 梯度误差容忍度

	// 8. 执行优化
	ceres::Solver::Summary summary;
	ceres::Solve(options, &problem, &summary);

	// 9. 输出结果（优化报告+参数+误差分析）
	std::cout << "\n" << summary.FullReport() << std::endl;

	// 打印最终优化参数
	std::cout << "\n==================== Final Estimated Parameters ====================" << std::endl;
	std::cout << "Initial x-velocity (vx0): " << params[0] << " px/s" << std::endl;
	std::cout << "Initial y-velocity (vy0): " << params[1] << " px/s" << std::endl;
	std::cout << "Gravitational acceleration (g): " << params[2] << " px/s²" << std::endl;
	std::cout << "Drag coefficient (k): " << params[3] << " 1/s" << std::endl;

	// 计算均方根误差（RMSE）：评估拟合精度
	double rmse = 0.0;
	for (int i = 0; i < num_frames; ++i) {
		const double vx0 = params[0], vy0 = params[1], g = params[2], k = params[3];
		const double dt = t_data[i];
		const double exp_term = exp(-k * dt);
		const double x_pred = x0 + (vx0 / k) * (1 - exp_term);
		const double y_pred = y0 + (vy0 + g / k) * (1 - exp_term) - (g / k) * dt;
		// 累加残差平方（x+y方向）
		rmse += (x_data[i] - x_pred) * (x_data[i] - x_pred) + (y_data[i] - y_pred) * (y_data[i] - y_pred);
	}
	rmse = std::sqrt(rmse / (2 * num_frames)); // 2*num_frames：总残差个数（每帧2个）
	std::cout << "=====================================================================" << std::endl;
	std::cout << "Fitting RMSE (x+y direction): " << rmse << " px" << std::endl;
	std::cout << "=====================================================================" << std::endl;

	// 关闭日志
	google::ShutdownGoogleLogging();
	return 0;
}