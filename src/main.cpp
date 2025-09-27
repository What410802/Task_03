#include <ceres/ceres.h>
#include <ceres/types.h>
#include <cstddef>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>

// Output configuration
const std::string OUTPUT_DIR = "../output/";
const std::string OUTPUT_FILENAME = "trajectory_result";

constexpr size_t best_initial_size = 256; // Best initial size for vectors

/**
 * @brief Structure to hold core trajectory data (time and coordinates)
 */
struct TrajectoryData {
	std::vector<double> t;  // Time in seconds
	std::vector<double> x;  // X coordinates in pixels (positive right)
	std::vector<double> y;  // Y coordinates in pixels (positive upward - reversed from image)
	
	TrajectoryData(size_t initial_size = best_initial_size){
		t.reserve(initial_size);
		x.reserve(initial_size);
		y.reserve(initial_size);
	}
};

/**
 * @brief Calculate predicted position using the trajectory model
 * @param t Time elapsed
 * @param x0 Initial x position
 * @param y0 Initial y position
 * @param params Model parameters [vx0, vy0, g, k]
 * @return Predicted (x, y) position in physical coordinates (y upward)
 */
std::pair<double, double> predictPosition(double t, double x0, double y0, const double* params) {
	const double vx0 = params[0];
	const double vy0 = params[1];
std::cout<<"### y0: "<<vy0<<std::endl;
	const double g = params[2];
	const double k = params[3];
	
	const double exp_term = exp(-k * t);
	const double x_pred = x0 + (vx0 / k) * (1 - exp_term);
	const double y_pred = y0 + (vy0 + g / k) * (1 - exp_term) - (g / k) * t;
	
	return {x_pred, y_pred};
}

/**
 * @brief Extract projectile trajectory from video with y-coordinate reversed (positive upward)
 * @param video_path Path to input video
 * @param[out] frame_height Height of video frames (needed for coordinate conversion)
 * @return TrajectoryData structure containing time and coordinate data
 */
TrajectoryData extractTrajectory(const std::string& video_path, int& frame_height) {
	TrajectoryData data;
	cv::VideoCapture cap(video_path);
	
	if (!cap.isOpened()) {
		LOG(FATAL) << "Failed to open video file: " << video_path;
	}

	// Video parameters (fixed 60 FPS as per task requirements)
	const double fps = cap.get(cv::CAP_PROP_FPS);
	const double frame_interval = 1.0 / fps;
	frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
	const int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
	LOG(INFO) << "Video info: " << frame_width << "x" << frame_height << ", " << fps << " FPS";

	cv::Mat frame, gray, blurred, thresh;
	int frame_idx = 0;
	
	while (cap.read(frame)) {
		// Image preprocessing
		cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
		cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);
		cv::adaptiveThreshold(blurred, thresh, 255, 
							 cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
							 cv::THRESH_BINARY_INV, 11, 2);

		// Contour detection
		std::vector<std::vector<cv::Point>> contours;
		std::vector<cv::Vec4i> hierarchy;
		cv::findContours(thresh, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

		// Find projectile contour
		bool found = false;
		for (const auto& contour : contours) {
			double area = cv::contourArea(contour);
			if (area < 10 || area > 1000) continue;

			double perimeter = cv::arcLength(contour, true);
			double circularity = (4 * M_PI * area) / (perimeter * perimeter + 1e-6);
			if (circularity < 0.5) continue;

			// Calculate center coordinates in image system (y increases downward)
			cv::Moments mom = cv::moments(contour);
			double x_img = mom.m10 / mom.m00;
			double y_img = mom.m01 / mom.m00;

			// Convert to physical coordinates (y increases upward) - ORIGINAL BEHAVIOR
			double y_phys = frame_height - y_img;

			// Store data with reversed y-coordinate
			data.t.push_back(frame_idx * frame_interval);
			data.x.push_back(x_img);  // x remains unchanged (right = positive)
			data.y.push_back(y_phys); // y is reversed (up = positive)
			found = true;
			break;
		}

		if (!found) {
			LOG(WARNING) << "Projectile not found in frame " << frame_idx;
		}

		frame_idx++;
	}

	cap.release();
	
	if (data.t.empty()) {
		LOG(FATAL) << "No trajectory data extracted from video!";
	}
	LOG(INFO) << "Successfully extracted " << data.t.size() << " valid frames";
	
	return data;
}

/**
 * @brief Ceres residual block for trajectory fitting (using original coordinate system)
 */
struct TrajectoryResidual {
	TrajectoryResidual(double t, double x_obs, double y_obs, double x0, double y0)
		: t_(t), x_obs_(x_obs), y_obs_(y_obs), x0_(x0), y0_(y0) {}

	template <typename T>
	bool operator()(const T* const params, T* residual) const {
		const T vx0 = params[0];
		const T vy0 = params[1];
		const T g = params[2];
		const T k = params[3];
		const T t = T(t_);

		const T exp_term = 1.0 - exp(-k * t);
		const T x_pred = x0_ + (vx0 / k) * exp_term;
		const T y_pred = y0_ + (vy0 + g / k) * exp_term - (g / k) * t;

		residual[0] = x_obs_ - x_pred;
		residual[1] = y_obs_ - y_pred;

		return true;
	}

private:
	const double t_;       // Time
	const double x_obs_;   // Observed x position (physical coordinates)
	const double y_obs_;   // Observed y position (physical coordinates, upward)
	const double x0_;      // Initial x position
	const double y0_;      // Initial y position
};

/**
 * @brief Save optimized parameters to text file
 */
void saveParameters(const std::string& filename, const double* params, double rmse) {
	std::ofstream file(filename);
	if (!file.is_open()) {
		LOG(ERROR) << "Failed to open parameter file for writing: " << filename;
		return;
	}
	
	file << "Projectile Trajectory Fitting Results" << std::endl;
	file << "======================================" << std::endl;
	file << "Initial x-velocity (vx0): " << params[0] << " px/s" << std::endl;
	file << "Initial y-velocity (vy0): " << params[1] << " px/s (positive = upward)" << std::endl;
	file << "Gravitational acceleration (g): " << params[2] << " px/s²" << std::endl;
	file << "Drag coefficient (k): " << params[3] << " 1/s" << std::endl;
	file << "Root Mean Square Error (RMSE): " << rmse << " px" << std::endl;
}

/**
 * @brief Draw fitted trajectory on video (converting back to image coordinates)
 */
void drawTrajectory(const std::string& input_path, const std::string& output_path,
				   const TrajectoryData& data, double x0, double y0, const double* params,
				   int frame_height) {
	cv::VideoCapture cap(input_path);
	if (!cap.isOpened()) {
		LOG(ERROR) << "Failed to open video for drawing: " << input_path;
		return;
	}

	// Get video dimensions
	const int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
	const double fps = cap.get(cv::CAP_PROP_FPS);
	const int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

	cv::VideoWriter out(output_path, 
					   cv::VideoWriter::fourcc('M','J','P','G'), 
					   fps, 
					   cv::Size(frame_width, frame_height));

	if (!out.isOpened()) {
		LOG(ERROR) << "Failed to create video writer for: " << output_path;
		return;
	}

	// Precompute all fitted points (convert back to image coordinates for drawing)
	std::vector<cv::Point> fitted_points; fitted_points.reserve(best_initial_size);
	for (double t : data.t) {
		auto [x_pred, y_pred] = predictPosition(t, x0, y0, params);
		// Convert physical y (upward) back to image y (downward) - ORIGINAL BEHAVIOR
		int y_img = frame_height - static_cast<int>(y_pred);
		fitted_points.emplace_back(static_cast<int>(x_pred), y_img);
	}

	// Process each frame
	cv::Mat frame;
	int frame_idx = 0;
	while (cap.read(frame)) {
		// Draw trajectory
		for (size_t i = 1; i < fitted_points.size() && i <= frame_idx; ++i) {
			cv::line(frame, fitted_points[i-1], fitted_points[i], cv::Scalar(0, 0, 255), 2);
		}

		// Draw current position marker
		if (frame_idx < fitted_points.size()) {
			cv::circle(frame, fitted_points[frame_idx], 5, cv::Scalar(0, 255, 0), -1);
		}

		// Add frame information
		std::string info = "Frame: " + std::to_string(frame_idx) + "/" + std::to_string(total_frames);
		cv::putText(frame, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 0, 0), 2);

		out.write(frame);
		frame_idx++;
	}

	cap.release();
	out.release();
}

int main(int argc, char** argv) {
	google::InitGoogleLogging(argv[0]);
	FLAGS_logtostderr = 1;

	// Extract trajectory data with original y-coordinate reversal (upward = positive)
	const std::string video_path = "../resources/video.mp4";
	int frame_height;  // Needed for coordinate conversion
	TrajectoryData data = extractTrajectory(video_path, frame_height);

	// Initial position (first frame in physical coordinates)
	const double x0 = data.x[0];
	const double y0 = data.y[0];
	LOG(INFO) << "Initial position (x0, y0): (" << x0 << ", " << y0 << ") px (y upward)";

	// Initial parameter guesses (vy0 positive for upward direction - ORIGINAL BEHAVIOR)
	double params[4] = {
		500.0,  // vx0: initial x velocity (positive right)
		1500.0,  // vy0: initial y velocity (positive upward)
		500.0,  // g: gravitational acceleration
		0.1     // k: drag coefficient
	};

	// Construct Ceres problem
	ceres::Problem problem;
	const uint n_effective_frames = data.t.size();
	for (uint i = 0; i < n_effective_frames; ++i) {
		ceres::CostFunction* cost_function =
			new ceres::AutoDiffCostFunction<TrajectoryResidual, 2, 4>(
				new TrajectoryResidual(data.t[i], data.x[i], data.y[i], x0, y0)
			);

		ceres::LossFunction* loss_function = new ceres::HuberLoss(1.0);
		problem.AddResidualBlock(cost_function, loss_function, params);
	}

	// Apply parameter bounds as specified in task
	problem.SetParameterLowerBound(params, 2, 100.0);   // g >= 100
	problem.SetParameterUpperBound(params, 2, 1000.0);  // g <= 1000
	problem.SetParameterLowerBound(params, 3, 0.01);    // k >= 0.01
	problem.SetParameterUpperBound(params, 3, 1.0);     // k <= 1.0

	// Configure solver
	ceres::Solver::Options options;
	options.linear_solver_type = ceres::SPARSE_SCHUR;
	options.minimizer_progress_to_stdout = true;
	options.max_num_iterations = 1000;
	options.function_tolerance = 1e-8;
	options.gradient_tolerance = 1e-10;

	// Run optimization
	ceres::Solver::Summary summary;
	ceres::Solve(options, &problem, &summary);
	std::cout << "\n" << summary.FullReport() << std::endl;

	// Calculate RMSE
	double rmse = 0.0;
	for (uint i = 0; i < n_effective_frames; ++i) {
		auto [x_pred, y_pred] = predictPosition(data.t[i], x0, y0, params);
		rmse += pow(data.x[i] - x_pred, 2) + pow(data.y[i] - y_pred, 2);
	}
	rmse = sqrt(rmse / (2 * n_effective_frames));

	// Output results
	std::cout << "\n==================== Final Parameters ====================" << std::endl;
	std::cout << "x0: " << x0 << "px; y0: " << y0 << "px" << std::endl;
	std::cout << "vx0: " << params[0] << " px/s (right)" << std::endl;
	std::cout << "vy0: " << params[1] << " px/s (upward)" << std::endl;
	std::cout << "g: " << params[2] << " px/s²" << std::endl;
	std::cout << "k: " << params[3] << " 1/s" << std::endl;
	std::cout << "RMSE: " << rmse << " px" << std::endl;
	std::cout << "==========================================================" << std::endl;

	// Save parameters and visualization
	saveParameters(OUTPUT_DIR + OUTPUT_FILENAME + ".txt", params, rmse);
	drawTrajectory(video_path, OUTPUT_DIR + OUTPUT_FILENAME + ".mp4", data, x0, y0, params, frame_height);

	LOG(INFO) << "Results saved to: " << OUTPUT_DIR;

	google::ShutdownGoogleLogging();
	return 0;
}
	