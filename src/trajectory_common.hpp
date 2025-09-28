#ifndef TRAJECTORY_COMMON_HPP
#define TRAJECTORY_COMMON_HPP

#include <ceres/ceres.h>
#include <opencv2/core/types.hpp>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <cmath>

namespace Config {
	constexpr auto 
		ORIGINAL_VIDEO_PATH = "../resources/video.mp4",
		OUTPUT_DIR = "../output/", 
		OUTPUT_FILENAME = "trajectory_result";
	constexpr size_t BEST_INITIAL_SIZE = 256;	// Initial size for std::vector
	
	constexpr double FPS = 60.0;
	
	constexpr double MIN_CONTOUR_AREA = 1e1;	// Boundaries for contour S
	constexpr double MAX_CONTOUR_AREA = 1e3;
	constexpr double MIN_CIRCULARITY = 0.5;		// Boundary for circularity
	
	constexpr int GAUSSIAN_BLUR_SIZE = 5;
	constexpr double GAUSSIAN_BLUR_SIGMA = 1.5;
	constexpr int ADAPTIVE_THRESH_BLOCK = 11;
	constexpr int ADAPTIVE_THRESH_C = 2;
	
	// Colors
	const cv::Scalar 
		red(0, 0, 255),
		green(0, 255, 0),
		blue(255, 0, 0);
	const cv::Point text_position(10, 30);
	
	inline void untie_io(){
		std::ios::sync_with_stdio(false);
		std::cin.tie(nullptr);
		std::cout.tie(nullptr);
	}
}

namespace TrajectoryFitting {
	template<class T>
	inline T norm_length(const T arg0, const T arg1){
		return sqrt(arg0*arg0+arg1*arg1);
	}
	
	/**
	 * @brief Core structure of a trajectory.
	 */
	struct TrajectoryData {
		std::vector<double> t; // time/s
		std::vector<double> x, y; // (x,y)/px; x>0 is right; y>0 is up
		
		/**
		 * @brief `reserve` version of initialization.
		 */
		inline TrajectoryData(const size_t initial_size = Config::BEST_INITIAL_SIZE) {
			t.reserve(initial_size);
			x.reserve(initial_size);
			y.reserve(initial_size);
		}
		/**
		 * @brief `resize` version of initialization.
		 */
		inline TrajectoryData(const bool flag, const size_t initial_size = Config::BEST_INITIAL_SIZE) {
			t.resize(initial_size);
			x.resize(initial_size);
			y.resize(initial_size);
		}
		
		inline auto operator[](const size_t i) const {
			return cv::Point2d(x[i], y[i]);
		}
	};

	/**
	 * @brief Template function for computing points on the trajectory
	 * @tparam T: double | ceres::Jet
	 * @return Predicted (x, y)
	 */
	template<typename T>
	inline std::pair<T, T> computePosition(const T &t, const T &x0, const T &y0, const T* const params) {
		const auto 
			&vx0 = params[0],
			&vy0 = params[1],
			&g = params[2],
			&k = params[3];
		
		const auto g_div_k = g / k;
		const auto exp_term = T(1.) - ceres::exp(- k * t);
		const T 
			x_pred = x0 + vx0 / k * exp_term,
			y_pred = y0 + (vy0 + g_div_k) / k * exp_term - g_div_k * t;
		
		return {x_pred, y_pred};
	}

	/**
	 * @brief double version of computePosition
	 */
	inline std::pair<double, double> predictPosition(double t, double x0, double y0, const double* params) {
		return computePosition<double>(t, x0, y0, params);
	}

	/**
	 * @brief extract projectile trajectory from video (up>0)
	 */
	inline TrajectoryData extractTrajectory(const std::string& video_path, uint& frame_height);

	/**
	 * @brief Ceres residual block, for trajectory fitting
	 */
	struct TrajectoryResidual {
		inline TrajectoryResidual(double t, double x_obs, double y_obs, double x0, double y0)
			: t_(t), x_obs_(x_obs), y_obs_(y_obs), x0_(x0), y0_(y0) {}

		template <typename T>
		inline bool operator()(const T* const params, T* residual) const {
			const auto [x_pred, y_pred] = computePosition(T(t_), T(x0_), T(y0_), params);
			residual[0] = T(x_obs_) - x_pred;
			residual[1] = T(y_obs_) - y_pred;
			return true;
		}

	private:
		const double t_;
		const double x_obs_, y_obs_;	// Observed x, y
		const double x0_, y0_;			// Initial x, y
	};

	/**
	 * @brief Draw trajectory in the given video
	 */
	void drawTrajectory(
		const std::string& input_path, const std::string& output_path,
		const TrajectoryData& data, const TrajectoryData& pred_data,
		uint frame_height
	);
} // namespace TrajectoryFitting

#endif // TRAJECTORY_COMMON_HPP