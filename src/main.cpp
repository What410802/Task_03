#include <ceres/ceres.h>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>

// 输出文件配置 - 在程序头部设定文件名
const std::string OUTPUT_DIR = "../output/";
const std::string OUTPUT_FILENAME = "trajectory_result";

// 保存参数到txt文件
bool saveParametersToFile(const std::string& filename, double vx0, double vy0, double g, double k, double rmse) {
	std::ofstream file(filename);
	if (!file.is_open()) {
		LOG(ERROR) << "无法打开文件写入参数: " << filename;
		return false;
	}
	
	file << "弹丸轨迹拟合结果" << std::endl;
	file << "==================" << std::endl;
	file << "初始x方向速度 (vx0): " << vx0 << " px/s" << std::endl;
	file << "初始y方向速度 (vy0): " << vy0 << " px/s" << std::endl;
	file << "重力加速度 (g): " << g << " px/s²" << std::endl;
	file << "阻力系数 (k): " << k << " 1/s" << std::endl;
	file << "拟合均方根误差 (RMSE): " << rmse << " px" << std::endl;
	
	file.close();
	return true;
}

// 在视频上绘制拟合轨迹并保存
bool drawAndSaveTrajectory(const std::string& input_video, const std::string& output_video,
						  const std::vector<double>& t_data, double x0, double y0,
						  double vx0, double vy0, double g, double k, int frame_height) {
	cv::VideoCapture cap(input_video);
	if (!cap.isOpened()) {
		LOG(ERROR) << "无法打开视频文件进行绘制: " << input_video;
		return false;
	}
	
	// 获取视频信息
	int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
	double fps = cap.get(cv::CAP_PROP_FPS);
	int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
	
	// 设置输出视频编码器
	cv::VideoWriter out(output_video, 
					   cv::VideoWriter::fourcc('M','J','P','G'), 
					   fps, 
					   cv::Size(frame_width, frame_height));
	
	if (!out.isOpened()) {
		LOG(ERROR) << "无法打开视频写入器: " << output_video;
		return false;
	}
std::cout<<"## vx0,vy0="<<vx0/1e3<<","<<vy0/1e3<<std::endl;
	// 计算所有拟合点
	std::vector<cv::Point> fitted_points;
	for (double t : t_data) {
		double exp_term = exp(-k * t);
		double x_pred = x0 + (vx0 / k) * (1 - exp_term);
		double y_pred = y0 + (vy0 + g / k) * (1 - exp_term) - (g / k) * t;
std::cout<<"### t="<<t<<"; x,y="<<x_pred<<","<<y_pred<<std::endl;
		// 转换回图像坐标（y轴方向反转）
		double y_img = frame_height - y_pred;
		fitted_points.emplace_back(static_cast<int>(x_pred), static_cast<int>(y_img));
	}
	
	// 逐帧绘制
	cv::Mat frame;
	int frame_idx = 0;
	while (cap.read(frame)) {
		// 绘制轨迹线
		for (size_t i = 1; i < fitted_points.size() && i <= frame_idx; ++i) {
			cv::line(frame, fitted_points[i-1], fitted_points[i], cv::Scalar(0, 0, 255), 2);
		}
		
		// 绘制当前点
		if (frame_idx < fitted_points.size()) {
			cv::circle(frame, fitted_points[frame_idx], 5, cv::Scalar(0, 255, 0), -1);
		}
		
		// 添加信息文字
		std::string info = "frame " + std::to_string(frame_idx) + "/" + std::to_string(total_frames);
		cv::putText(frame, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 0, 0), 2);
		
		// 写入输出视频
		out.write(frame);
		frame_idx++;
	}
	
	cap.release();
	out.release();
	return true;
}

// 轨迹提取工具函数
bool ExtractTrajectory(const std::string& video_path,
					   std::vector<double>& t_data,
					   std::vector<double>& x_data,
					   std::vector<double>& y_data,
					   int& frame_height) {
	// 打开视频
	cv::VideoCapture cap(video_path);
	if (!cap.isOpened()) {
		LOG(ERROR) << "无法打开视频文件: " << video_path;
		return false;
	}

	// 视频参数
	const double fps = 60.0;
	const double frame_interval = 1.0 / fps;
	frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
	const int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
	LOG(INFO) << "视频信息: " << frame_width << "x" << frame_height << ", " << fps << " FPS";

	// 逐帧提取弹丸坐标
	cv::Mat frame, gray, blurred, thresh;
	int frame_idx = 0;
	while (cap.read(frame)) {
		// 图像预处理
		cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
		cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);
		cv::adaptiveThreshold(blurred, thresh, 255, 
							  cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
							  cv::THRESH_BINARY_INV, 11, 2);

		// 轮廓检测
		std::vector<std::vector<cv::Point>> contours;
		std::vector<cv::Vec4i> hierarchy;
		cv::findContours(thresh, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

		// 筛选弹丸
		bool found_projectile = false;
		for (const auto& contour : contours) {
			double area = cv::contourArea(contour);
			if (area < 10 || area > 1000) continue;

			double perimeter = cv::arcLength(contour, true);
			double circularity = (4 * M_PI * area) / (perimeter * perimeter + 1e-6);
			if (circularity < 0.5) continue;

			// 计算弹丸中心
			cv::Moments mom = cv::moments(contour);
			double x = mom.m10 / mom.m00;
			double y = mom.m01 / mom.m00;

			// 转换为物理坐标系（y轴向上）
			double y_phys = frame_height - y;

			// 保存数据
			t_data.push_back(frame_idx * frame_interval);
			x_data.push_back(x);
			y_data.push_back(y_phys);
			found_projectile = true;
			break;
		}

		if (!found_projectile) {
			LOG(WARNING) << "在帧 " << frame_idx << " 中未检测到弹丸";
		}

		frame_idx++;
	}

	// 数据有效性检查
	cap.release();
	if (t_data.empty()) {
		LOG(ERROR) << "未从视频中提取到轨迹数据!";
		return false;
	}
	LOG(INFO) << "成功提取 " << t_data.size() << " 帧有效数据";
	return true;
}

// Ceres残差模型
struct TrajectoryResidual {
	TrajectoryResidual(double t, double x_obs, double y_obs, double x0, double y0)
		: t_(t), x_obs_(x_obs), y_obs_(y_obs), x0_(x0), y0_(y0) {}

	template <typename T>
	bool operator()(const T* const params, T* residual) const {
		// 解包优化参数
		const T vx0 = params[0];
		const T vy0 = params[1];
		const T g = params[2];
		const T k = params[3];
		const T dt = T(t_);

		// 计算模型预测值
		const T exp_term = ceres::exp(-k * dt);
		const T x_pred = x0_ + (vx0 / k) * (T(1.0) - exp_term);
		const T y_pred = y0_ + (vy0 + g / k) * (T(1.0) - exp_term) - (g / k) * dt;

		// 残差 = 观测值 - 预测值
		residual[0] = x_obs_ - x_pred;
		residual[1] = y_obs_ - y_pred;

		return true;
	}

private:
	const double t_;       // 观测时间
	const double x_obs_;   // x方向观测值
	const double y_obs_;   // y方向观测值
	const double x0_;      // 初始x位置
	const double y0_;      // 初始y位置
};

// 主函数
int main(int argc, char** argv) {
	std::ios::sync_with_stdio(false);
	std::cin.tie(nullptr);
	std::cout.tie(nullptr);

	// 初始化日志
	google::InitGoogleLogging(argv[0]);
	FLAGS_logtostderr = 1;

	// 提取视频轨迹数据
	const std::string video_path = "../resources/video.mp4";
	std::vector<double> t_data, x_data, y_data;
	int frame_height;
	
	if (!ExtractTrajectory(video_path, t_data, x_data, y_data, frame_height)) {
		LOG(FATAL) << "轨迹提取失败，程序退出";
		return -1;
	}

	// 固定初始位置
	const double x0 = x_data[0];
	const double y0 = y_data[0];
	LOG(INFO) << "初始位置 (x0, y0): (" << x0 << ", " << y0 << ") px";

	// 初始化优化参数
	double params[4] = {
		500.0,  // vx0
		500.0,  // vy0
		500.0,  // g
		0.5     // k
	};

	// 构建Ceres优化问题
	ceres::Problem problem;
	const uint num_frames = t_data.size();
	for (uint i = 0; i < num_frames; ++i) {
		ceres::CostFunction* cost_function = new ceres::AutoDiffCostFunction<TrajectoryResidual, 2, 4>(
				new TrajectoryResidual(t_data[i], x_data[i], y_data[i], x0, y0)
			);

		ceres::LossFunction* loss_function = new ceres::HuberLoss(1.0);
		problem.AddResidualBlock(cost_function, loss_function, params);
	}

	// 设置参数上下界
	problem.SetParameterLowerBound(params, 2, 100.0);
	problem.SetParameterUpperBound(params, 2, 1000.0);
	problem.SetParameterLowerBound(params, 3, 0.01);
	problem.SetParameterUpperBound(params, 3, 1.0);

	// 配置求解器
	ceres::Solver::Options options;
	options.linear_solver_type = ceres::DENSE_QR;
	options.minimizer_progress_to_stdout = true;
	options.max_num_iterations = 100;
	options.function_tolerance = 1e-8;
	options.gradient_tolerance = 1e-10;

	// 执行优化
	ceres::Solver::Summary summary;
	ceres::Solve(options, &problem, &summary);

	// 计算均方根误差
	double rmse = 0.0;
	for (int i = 0; i < num_frames; ++i) {
		const double vx0 = params[0], vy0 = params[1], g = params[2], k = params[3];
		const double dt = t_data[i];
		const double exp_term = exp(-k * dt);
		const double x_pred = x0 + (vx0 / k) * (1 - exp_term);
		const double y_pred = y0 + (vy0 + g / k) * (1 - exp_term) - (g / k) * dt;
		rmse += (x_data[i] - x_pred) * (x_data[i] - x_pred) + (y_data[i] - y_pred) * (y_data[i] - y_pred);
	}
	rmse = sqrt(rmse / (2 * num_frames));

	// 输出结果
	std::cout << "\n" << summary.FullReport() << std::endl;

	std::cout << "\n==================== 最终拟合参数 ====================" << std::endl;
	std::cout << "初始x方向速度 (vx0): " << round(params[0]) << " px/s" << std::endl;
	std::cout << "初始y方向速度 (vy0): " << round(params[1]) << " px/s" << std::endl;
	std::cout << "重力加速度 (g): " << params[2] << " px/s²" << std::endl;
	std::cout << "阻力系数 (k): " << params[3] << " 1/s" << std::endl;
	std::cout << "拟合均方根误差 (RMSE): " << rmse << " px" << std::endl;
	std::cout << "======================================================" << std::endl;

	// 保存参数到txt文件
	std::string param_file = OUTPUT_DIR + OUTPUT_FILENAME + ".txt";
	if (saveParametersToFile(param_file, params[0], params[1], params[2], params[3], rmse)) {
		LOG(INFO) << "参数已保存至: " << param_file;
	} else {
		LOG(WARNING) << "参数保存失败";
	}

	// 绘制轨迹并保存视频
	std::string video_file = OUTPUT_DIR + OUTPUT_FILENAME + ".mp4";
	if (drawAndSaveTrajectory(video_path, video_file, t_data, x0, y0, params[0], params[1], params[2], params[3], frame_height)) {
		LOG(INFO) << "带轨迹的视频已保存至: " << video_file;
	} else {
		LOG(WARNING) << "视频保存失败";
	}

	// 关闭日志
	google::ShutdownGoogleLogging();
	return 0;
}
