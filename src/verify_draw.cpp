#include "trajectory_common.hpp"
#include <cstddef>
#include <glog/logging.h>
#include <fstream>
// #include <sstream>
#include <opencv2/imgproc.hpp>
#include <string>
#include <tuple>
#include <vector>

namespace myu { // my utility
	/**
	 * @brief Discard objects from the in-stream (chars from the stdin/fin) until met the given object (inclusive).
	 */
	template<typename T, template<typename, typename = std::char_traits<T>> class T_stream>
	inline T_stream<T>& stdin_jump_to_char(T_stream<T>& i, const T c){ // Not supporting to put T_stream<T>:: before stdin_jump_to_char
		i.ignore(std::numeric_limits<std::streamsize>::max(), c);
		return i;
	}
	template<typename T, template<typename, typename = std::char_traits<T>> class T_stream>
	inline T_stream<T>& stdin_jump_line(T_stream<T>& i) {
		return stdin_jump_to_char(i, '\n');
	}
	template<typename T, template<typename, typename = std::char_traits<T>> class T_stream>
	inline T_stream<T>& stdin_jump_CSV_row_cell(T_stream<T>& i) {
		return stdin_jump_to_char(i, ',');
	}
}

namespace TrajectoryFitting {
	/**
	 * @brief Load parameters for verify & plot from CSV
	 */
	std::tuple<bool, TrajectoryData, TrajectoryData> loadParametersFromCSV(const std::string& filename) {
		std::ifstream file(filename);
		if (!file.is_open()) {
			LOG(ERROR) << "Cannot open CSV: " << filename;
			return {false, {}, {}};
		}
		
		// Read parameters
		double params[4];		
		myu::stdin_jump_line(file); // >> "Parameter,Value,Unit\n"
		for (size_t i = 0; i < 4; ++i) {
			myu::stdin_jump_CSV_row_cell(file) >> params[i]; myu::stdin_jump_line(file);
		}
		for (size_t i = 0; i < 5; ++i) {
			myu::stdin_jump_CSV_row_cell(file); myu::stdin_jump_CSV_row_cell(file); myu::stdin_jump_line(file);
		}
		
		// Read trajectory data
		myu::stdin_jump_line(file);
		size_t data_t_size;
		myu::stdin_jump_CSV_row_cell(file) >> data_t_size; myu::stdin_jump_line(file);
		TrajectoryData data(true, data_t_size), pred_data(true, data_t_size); // Use resize instead of reserve to initialize elements.
		
		for (size_t i = 0; i < data_t_size; ++i) {
			myu::stdin_jump_line(file) >> data.t[i];
			myu::stdin_jump_CSV_row_cell(file) >> data.x[i];
			myu::stdin_jump_CSV_row_cell(file) >> data.y[i];
			myu::stdin_jump_CSV_row_cell(file) >> pred_data.x[i];
			myu::stdin_jump_CSV_row_cell(file) >> pred_data.y[i]; // The '\n' is handled by the next line.
		}

		file.close();
		return {!data.t.empty(), data, pred_data};
	}
	
	inline auto upsidedown(cv::Point2d p, const uint height){
		return cv::Point2d(p.x, height - p.y);
	}

	/**
	 * @brief Draw trajectory.
	 */
	void drawTrajectory(
		const std::string& input_path, const std::string& output_path,
		const TrajectoryData& data, const TrajectoryData& pred_data,
		const uint frame_height
	) {
		cv::VideoCapture cap(input_path);
		CHECK(cap.isOpened()) << "Cannot open video to draw on it: " << input_path;

		const uint 
			frame_width = static_cast<uint>(cap.get(cv::CAP_PROP_FRAME_WIDTH)),
			total_frames = static_cast<uint>(cap.get(cv::CAP_PROP_FRAME_COUNT));

		cv::VideoWriter out(
			output_path, 
			cv::VideoWriter::fourcc('M','J','P','G'), 
			Config::FPS, 
			cv::Size(frame_width, frame_height)
		);

		// Making the video
		cv::Mat frame;
		size_t frame_idx = 0;
		const auto data_size = pred_data.t.size(); // CACHE
		std::vector<cv::Point> points(data_size); // BIG CACHE
		for (size_t i = 0; i < data_size; ++i) {
			points[i] = upsidedown(pred_data[i], frame_height);
		}
		while (cap.read(frame)) {
			// Draw the route curve
			cv::polylines(frame, points, false, Config::red);

			// // Draw points
			// if (frame_idx < data_size) {
			// 	cv::circle(frame, pred_data[frame_idx], 5, Config::green, -1);
			// }

			// Add info text at the :tl of the frame
			const std::string info = "Frame " + std::to_string(frame_idx) + "/" + std::to_string(total_frames);
			cv::putText(frame, info, Config::text_position, cv::FONT_HERSHEY_SIMPLEX, 1, Config::blue, 2);

			out.write(frame);
			++frame_idx;
		}

		cap.release();
		out.release();
	}
} // namespace TrajectoryFitting

int main(int argc, char** argv) {
	Config::untie_io();
	google::InitGoogleLogging(argv[0]);
	FLAGS_logtostderr = true;

	// Read CSV
	const std::string csv_path = std::string(Config::OUTPUT_DIR) + Config::OUTPUT_FILENAME + ".csv";
	auto [flag, data, pred_data] = TrajectoryFitting::loadParametersFromCSV(csv_path);

	if (!flag) {
		LOG(ERROR) << "Read CSV failed";
		return 1;
	}

	cv::VideoCapture cap(Config::ORIGINAL_VIDEO_PATH);
	CHECK(cap.isOpened()) << "Cannot open the original video: " << Config::ORIGINAL_VIDEO_PATH;
	const uint frame_height = static_cast<uint>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
	cap.release();

	// Draw the video
	const std::string output_video = std::string(Config::OUTPUT_DIR) + Config::OUTPUT_FILENAME + ".mp4";
	TrajectoryFitting::drawTrajectory(Config::ORIGINAL_VIDEO_PATH, output_video, data, pred_data, frame_height);

	google::ShutdownGoogleLogging();
	return 0;
}