#include "trajectory_common.hpp"
#include <cmath>
#include <glog/logging.h>
#include <iostream>
#include <fstream>
#include <ceres/types.h>

namespace TrajectoryFitting {
	/**
	 * @brief Extract projectile trajectory (up>0)
	 */
	inline TrajectoryData extractTrajectory(const std::string& video_path, uint& frame_height) {
		TrajectoryData data;
		cv::VideoCapture original_video(video_path);
		CHECK(original_video.isOpened()) << "Cannot open video: " << video_path;

		const double frame_interval = 1. / Config::FPS;
		frame_height = static_cast<uint>(original_video.get(cv::CAP_PROP_FRAME_HEIGHT));
		const uint frame_width = static_cast<uint>(original_video.get(cv::CAP_PROP_FRAME_WIDTH));

		cv::Mat frame, processed, thresh;
		cv::Moments mom;
		size_t frame_idx = 0;
		constexpr auto PI_times_4 = 4 * M_PI; // CACHE
		while (original_video.read(frame)) {
			// Preprocess
			cv::cvtColor(frame, processed, cv::COLOR_BGR2GRAY);
			cv::GaussianBlur(processed, processed, cv::Size(Config::GAUSSIAN_BLUR_SIZE, Config::GAUSSIAN_BLUR_SIZE), Config::GAUSSIAN_BLUR_SIGMA);
			cv::adaptiveThreshold(processed, thresh, 0xff, 
								cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
								cv::THRESH_BINARY_INV, 
								Config::ADAPTIVE_THRESH_BLOCK, 
								Config::ADAPTIVE_THRESH_C);

			// Get contour
			std::vector<std::vector<cv::Point>> contours;
			cv::findContours(thresh, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

			for (const auto& contour : contours) {
				const double area = cv::contourArea(contour);
				if (area < Config::MIN_CONTOUR_AREA || area > Config::MAX_CONTOUR_AREA) 
					continue;
				const double perimeter = cv::arcLength(contour, true);
				if (perimeter <= 1e-6)
					continue;
				const double circularity = (PI_times_4 * area) / (perimeter * perimeter);
				if (circularity < Config::MIN_CIRCULARITY) 
					continue;

				// Get the center on the OpenCV coordinate (down>0)
				mom = cv::moments(contour);
				const double 
					x_img = mom.m10 / mom.m00,
					y_img = mom.m01 / mom.m00;
				// Turn into up>0 system
				const double y_phys = frame_height - y_img;

				data.t.push_back(frame_idx * frame_interval);
				data.x.push_back(x_img);
				data.y.push_back(y_phys);
				
				// LOG(INFO) << "Projectile found. Frame " << frame_idx; // Uncomment this when debugging.
				break;
			}
			
			++frame_idx;
		}

		original_video.release();
		LOG(INFO) << "Effective #frames discovered: " << data.t.size();
		
		return data;
	}

	/**
	 * @brief Save parameters fitted to the CSV
	 */
	inline void saveParametersToCSV(
			const std::string& filename, const double* const params, const double mse, 
			const double x0, const double y0, const TrajectoryData& data
		) {
		std::ofstream file(filename);
		// CHECK(file.is_open()) << "无法打开文件进行写入: " << filename; // Optimized for performance

		// Writing parameters
		file 
			<< "Parameter,Value,Unit\n"
			<< "vx0,"	<< params[0]	<< ",px/s\n"
			<< "vy0,"	<< params[1]	<< ",px/s\n"
			<< "g,"		<< params[2]	<< ",px/s^2\n"
			<< "k,"		<< params[3]	<< ",1/s\n"
			<< "x0,"	<< x0			<< ",px\n"
			<< "y0,"	<< y0			<< ",px\n"
			<< "|v0|,"	<< TrajectoryFitting::norm_length(params[0], params[1])	<< ",px/s\n"
			<< "<v0,x>"	<< atan2(params[1], params[0])	<< ",rad\n"
			<< "MSE,"	<< mse			<< ",px^2\n"
		;
		
		file << '\n';
		// Writing trajectory data
		const auto data_t_size = data.t.size(); // CACHE
		file << "Trajectory data length:," << data_t_size << '\n';
		file << "t,x observed,y observed,x predicted,y predicted\n";
		for (size_t i = 0; i < data_t_size; ++i) {
			const auto [x_pred, y_pred] = predictPosition(data.t[i], x0, y0, params);
			file 
				<< data.t[i] << ","
				<< data.x[i] << ","
				<< data.y[i] << ","
				<< x_pred << ","
				<< y_pred << "\n";
		}
	}
} // namespace TrajectoryFitting

int main(int argc, char** argv) {
	Config::untie_io();
	google::InitGoogleLogging(argv[0]);
	FLAGS_logtostderr = true;

	uint frame_height;
	const auto data = TrajectoryFitting::extractTrajectory(Config::ORIGINAL_VIDEO_PATH, frame_height);

	// Get x0, y0
	const auto 
		x0 = data.x[0],
		y0 = data.y[0];
	LOG(INFO) << "(x0, y0): (" << x0 << ", " << y0 << ") px (up>0)";

	// Initial parameters
	double params[4] = {
		500.0,	// vx0
		1500.0,	// vy0 (up>0)
		500.0,	// g
		0.1		// k
	};

	// Ceres constructing
	ceres::Problem problem;
	const auto n_frames = data.t.size(); // CACHE
	for (size_t i = 0; i < n_frames; ++i) {
		ceres::CostFunction* cost_function =
			new ceres::AutoDiffCostFunction<TrajectoryFitting::TrajectoryResidual, 2, 4>(
				new TrajectoryFitting::TrajectoryResidual(data.t[i], data.x[i], data.y[i], x0, y0)
			);
		problem.AddResidualBlock(cost_function, nullptr, params);
	}

	// Parameter boundaries
	problem.SetParameterLowerBound(params, 2, 1e2);		// g >= 100
	problem.SetParameterUpperBound(params, 2, 1e3);		// g <= 1000
	problem.SetParameterLowerBound(params, 3, 1e-2);	// k >= 0.01
	problem.SetParameterUpperBound(params, 3, 1e0);		// k <= 1.0

	// COnstruct solver
	ceres::Solver::Options options;
	options.linear_solver_type = ceres::SPARSE_SCHUR;
	options.minimizer_progress_to_stdout = true;
	options.max_num_iterations = 1000;
	options.function_tolerance = 1e-8;
	options.gradient_tolerance = 1e-10;

	ceres::Solver::Summary summary;
	ceres::Solve(options, &problem, &summary);
	std::cout << "\n" << summary.FullReport() << std::endl;

	// get MSE
	double mse = 0.0;
	for (size_t i = 0; i < n_frames; ++i) {
		auto [x_pred, y_pred] = TrajectoryFitting::predictPosition(data.t[i], x0, y0, params);
		mse += pow(data.x[i] - x_pred, 2) + pow(data.y[i] - y_pred, 2);
	}
	mse /= (2 * n_frames);  // 平均每个坐标的误差

	// Save to CSV
	const std::string output_prefix = std::string(Config::OUTPUT_DIR) + Config::OUTPUT_FILENAME;
	TrajectoryFitting::saveParametersToCSV(output_prefix + ".csv", params, mse, x0, y0, data);

	google::ShutdownGoogleLogging();
	return 0;
}