#include "inspector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

// Resizes along the rows only. The caller transposes to handle the other direction.
cv::Mat resize_width(const cv::Mat& image, int width) {
  const double scale = static_cast<double>(image.cols) / width;
  const double support = std::max(scale, 1.0);
  cv::Mat output(image.rows, width, CV_8UC3);
  std::vector<double> weights;

  for (int x = 0; x < width; ++x) {
    const double center = (x + 0.5) * scale;
    const int first = std::max(0, static_cast<int>(center - support + 0.5));
    const int last = std::min(image.cols, static_cast<int>(center + support + 0.5));
    weights.clear();
    double total = 0;
    for (int i = first; i < last; ++i) {
      const double distance = std::abs((i + 0.5 - center) / support);
      weights.push_back(std::max(0.0, 1.0 - distance));
      total += weights.back();
    }
    for (int y = 0; y < image.rows; ++y) {
      const auto* row = image.ptr<cv::Vec3b>(y);
      cv::Vec3d sum(0, 0, 0);
      for (int i = first; i < last; ++i) {
        sum += weights[i - first] * cv::Vec3d(row[i]);
      }
      auto& pixel = output.at<cv::Vec3b>(y, x);
      for (int c = 0; c < 3; ++c) {
        pixel[c] = cv::saturate_cast<uchar>(std::floor(sum[c] / total + 0.5));
      }
    }
  }
  return output;
}

}  // namespace

cv::Mat resize_like_training(const cv::Mat& image, int height, int width) {
  if (image.empty() || image.type() != CV_8UC3 || height <= 0 || width <= 0) {
    throw std::invalid_argument("resize needs an 8-bit color image and a valid size");
  }
  cv::Mat result = image;
  if (result.cols != width) result = resize_width(result, width);
  if (result.rows != height) result = resize_width(result.t(), height).t();
  return result;
}

Inspector::Inspector(const std::filesystem::path& folder, int threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "defect-inspect") {
  std::ifstream file(folder / "metadata.json");
  if (!file) throw std::runtime_error("cannot read " + (folder / "metadata.json").string());
  const auto metadata = nlohmann::json::parse(file);
  threshold_ = metadata.at("threshold").get<float>();
  height_ = metadata.at("input_size").at(0).get<int>();
  width_ = metadata.at("input_size").at(1).get<int>();
  input_.resize(3UL * height_ * width_);

  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(threads);
  session_ = Ort::Session(env_, (folder / "model.onnx").c_str(), options);
}

Result Inspector::inspect(const cv::Mat& image) {
  const cv::Mat small = resize_like_training(image, height_, width_);
  // The model wants all red values first, then green, then blue.
  const size_t plane = static_cast<size_t>(height_) * width_;
  for (int y = 0; y < height_; ++y) {
    const auto* row = small.ptr<cv::Vec3b>(y);
    for (int x = 0; x < width_; ++x) {
      for (int c = 0; c < 3; ++c) {
        input_[c * plane + static_cast<size_t>(y) * width_ + x] = row[x][c] / 255.0F;
      }
    }
  }

  const std::array<int64_t, 4> shape{1, 3, height_, width_};
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<float>(memory, input_.data(), input_.size(),
                                                shape.data(), shape.size());
  const std::array<const char*, 1> inputs{"input"};
  const std::array<const char*, 1> outputs{"pred_score"};

  const auto start = std::chrono::steady_clock::now();
  const auto results =
      session_.Run(Ort::RunOptions{nullptr}, inputs.data(), &tensor, 1, outputs.data(), 1);
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - start;

  const float score = *results.front().GetTensorData<float>();
  return {score, score >= threshold_, elapsed.count()};
}
