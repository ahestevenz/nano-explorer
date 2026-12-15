// Run the robot's ORB-SLAM3 (the copy inside the pyorbslam fork) offline on one
// `nano-explorer map record` dataset, monocular, monocular-inertial or
// gyro-aided monocular, and log what the decision gates in ADDING_IMU.md need:
// tracking state, map changes and IMU initialization per frame.
//
//   orbslam3_offline <mono|mono_inertial|mono_gyro> VOCABULARY SETTINGS RECORDING
//                    OUT_DIR [--times FILE] [--step N] [--speed X]
//
//   mono_gyro     MONOCULAR plus the IMU samples, for the fork's gyro-aided
//                 motion model (settings need GyroAid.Enabled: 1, UpAxis, Tbc)
//
//   --times FILE  frame list, ns per line (default RECORDING/times_trimmed.txt)
//   --step N      use every Nth frame (5 ~ the robot's ~6 fps live rate); all
//                 IMU samples are still used
//   --speed X     playback speed: 1 real time (default), 0 as fast as possible.
//                 Faster than real time leaves less time to local mapping than
//                 the robot has.
//
// Writes to OUT_DIR:
//   frames.csv        per frame: state, map id, IMU init, tracked points, pose
//   kf_map<ID>.txt    keyframe trajectory of each map left in the atlas (EuRoC:
//                     t[ns] x y z qx qy qz qw; IMU body pose in inertial mode)
//   summary.txt       key=value totals (also printed)
//
// Recording layout (EuRoC): mav0/cam0/data/<t_ns>.png, mav0/imu0/data.csv
// (t_ns, gyro xyz [rad/s], acc xyz [m/s^2]), both on CLOCK_MONOTONIC with the
// Kalibr time offset already applied to the IMU (helpers/shift_imu_time.py).

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "ImuTypes.h"
#include "System.h"

namespace {

struct ImuData {
  std::vector<long long> t_ns;
  std::vector<cv::Point3f> acc;
  std::vector<cv::Point3f> gyr;
};

void Usage() {
  std::cerr << "usage: orbslam3_offline <mono|mono_inertial|mono_gyro> VOCABULARY SETTINGS RECORDING"
               " OUT_DIR [--times FILE] [--step N] [--speed X]"
            << std::endl;
}

std::vector<long long> LoadTimes(const std::string &path) {
  std::vector<long long> times;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    times.push_back(std::stoll(line));
  }
  return times;
}

bool LoadImu(const std::string &path, ImuData *imu) {
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    for (char &c : line)
      if (c == ',') c = ' ';
    std::istringstream ss(line);
    long long t;
    float w[3], a[3];
    if (!(ss >> t >> w[0] >> w[1] >> w[2] >> a[0] >> a[1] >> a[2])) continue;
    imu->t_ns.push_back(t);
    imu->gyr.emplace_back(w[0], w[1], w[2]);
    imu->acc.emplace_back(a[0], a[1], a[2]);
  }
  return !imu->t_ns.empty();
}

const char *StateName(int state) {
  switch (state) {
    case -1: return "SYSTEM_NOT_READY";
    case 0: return "NO_IMAGES_YET";
    case 1: return "NOT_INITIALIZED";
    case 2: return "OK";
    case 3: return "RECENTLY_LOST";
    case 4: return "LOST";
    case 5: return "OK_KLT";
    default: return "UNKNOWN";
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 6) {
    Usage();
    return 2;
  }
  const std::string mode = argv[1];
  const std::string vocabulary = argv[2];
  const std::string settings = argv[3];
  const std::string recording = argv[4];
  const std::string out_dir = argv[5];
  std::string times_path = recording + "/times_trimmed.txt";
  int step = 1;
  double speed = 1.0;
  for (int i = 6; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) {
      Usage();
      return 2;
    }
    if (arg == "--times") {
      times_path = argv[++i];
    } else if (arg == "--step") {
      step = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--speed") {
      speed = std::atof(argv[++i]);
    } else {
      Usage();
      return 2;
    }
  }
  if (mode != "mono" && mode != "mono_inertial" && mode != "mono_gyro") {
    Usage();
    return 2;
  }
  const bool inertial = mode == "mono_inertial";
  const bool gyro_aided = mode == "mono_gyro";
  const bool use_imu = inertial || gyro_aided;

  std::vector<long long> all_times = LoadTimes(times_path);
  std::vector<long long> times;
  for (size_t i = 0; i < all_times.size(); i += step) times.push_back(all_times[i]);
  if (times.empty()) {
    std::cerr << "no frames in " << times_path << std::endl;
    return 1;
  }

  ImuData imu;
  if (use_imu && !LoadImu(recording + "/mav0/imu0/data.csv", &imu)) {
    std::cerr << "no IMU samples in " << recording << "/mav0/imu0/data.csv" << std::endl;
    return 1;
  }

  std::cout << "Recording " << recording << ": " << times.size() << " frames (step " << step
            << ", speed " << speed << "), " << imu.t_ns.size() << " IMU samples, mode " << mode
            << std::endl;

  ORB_SLAM3::System slam(vocabulary, settings,
                         inertial ? ORB_SLAM3::System::IMU_MONOCULAR
                                  : ORB_SLAM3::System::MONOCULAR,
                         false);
  ORB_SLAM3::Atlas *atlas = slam.GetAtlas();
  if (gyro_aided && !slam.GetTracker()->GetGyroAidEnabled()) {
    std::cerr << "mono_gyro: gyro aid is off, check GyroAid.* and Tbc in " << settings
              << std::endl;
    return 1;
  }

  std::ofstream frames(out_dir + "/frames.csv");
  frames << "t_ns,state,map_id,imu_init,imu_ba2,tracked_points,track_ms,x,y,z\n";
  frames << std::fixed;

  // Start from the last IMU sample at or before the first frame, as
  // ORB-SLAM3's mono_inertial_euroc does.
  size_t imu_i = 0;
  if (use_imu) {
    while (imu_i < imu.t_ns.size() && imu.t_ns[imu_i] <= times[0]) ++imu_i;
    if (imu_i > 0) --imu_i;
  }

  std::map<int, int> state_count;
  std::set<unsigned long> maps_seen;
  double first_ok_s = -1, imu_init_s = -1, imu_ba2_s = -1, track_ms_total = 0;
  const double t0_s = times[0] * 1e-9;

  for (size_t i = 0; i < times.size(); ++i) {
    const std::string image_path =
        recording + "/mav0/cam0/data/" + std::to_string(times[i]) + ".png";
    cv::Mat image = cv::imread(image_path, cv::IMREAD_UNCHANGED);
    if (image.empty()) {
      std::cerr << "can't read " << image_path << std::endl;
      return 1;
    }
    const double t_s = times[i] * 1e-9;

    std::vector<ORB_SLAM3::IMU::Point> measurements;
    if (use_imu) {
      while (imu_i < imu.t_ns.size() && imu.t_ns[imu_i] <= times[i]) {
        measurements.emplace_back(imu.acc[imu_i], imu.gyr[imu_i], imu.t_ns[imu_i] * 1e-9);
        ++imu_i;
      }
    }

    const auto start = std::chrono::steady_clock::now();
    const Sophus::SE3f Tcw = slam.TrackMonocular(image, t_s, measurements);
    const double track_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count();
    track_ms_total += track_ms;

    const int state = slam.GetTrackingState();
    ORB_SLAM3::Map *map = atlas->GetCurrentMap();
    const unsigned long map_id = map ? map->GetId() : 0;
    const bool imu_init = inertial && map && map->isImuInitialized();
    const bool imu_ba2 = inertial && map && map->GetIniertialBA2();
    int tracked = 0;
    for (const auto &point : slam.GetTrackedMapPoints())
      if (point) ++tracked;

    ++state_count[state];
    if (map) maps_seen.insert(map_id);
    if (state == 2 && first_ok_s < 0) first_ok_s = t_s - t0_s;
    if (imu_init && imu_init_s < 0) imu_init_s = t_s - t0_s;
    if (imu_ba2 && imu_ba2_s < 0) imu_ba2_s = t_s - t0_s;

    frames << times[i] << "," << state << "," << map_id << "," << imu_init << "," << imu_ba2
           << "," << tracked << "," << std::setprecision(1) << track_ms;
    if (state == 2) {
      const Eigen::Vector3f c = Tcw.inverse().translation();
      frames << std::setprecision(4) << "," << c(0) << "," << c(1) << "," << c(2) << "\n";
    } else {
      frames << ",,,\n";
    }
    // Flush every frame: ORB-SLAM3 can crash (e.g. after a map merge) and the
    // buffered tail would be lost. At ~30 lines/s this costs nothing.
    frames.flush();

    if (speed > 0 && i + 1 < times.size()) {
      const double wait_s = (times[i + 1] - times[i]) * 1e-9 / speed - track_ms / 1000.0;
      if (wait_s > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait_s));
    }
  }
  frames.close();

  slam.Shutdown();
  // This fork's Shutdown() doesn't wait for local mapping / loop closing to
  // stop (the wait loop is commented out); give them time before reading maps.
  std::this_thread::sleep_for(std::chrono::seconds(3));

  std::vector<ORB_SLAM3::Map *> maps = atlas->GetAllMaps();
  std::ostringstream map_list;
  for (ORB_SLAM3::Map *m : maps) {
    const unsigned long kfs = m->KeyFramesInMap();
    map_list << " " << m->GetId() << ":" << kfs << "kf";
    if (inertial) map_list << (m->isImuInitialized() ? "/imu" : "/noimu");
    if (kfs > 0)
      slam.SaveKeyFrameTrajectoryEuRoC(out_dir + "/kf_map" + std::to_string(m->GetId()) + ".txt",
                                       m);
  }

  const double n = static_cast<double>(times.size());
  std::ostringstream summary;
  summary << std::fixed << std::setprecision(2);
  summary << "mode=" << mode << "\n";
  summary << "recording=" << recording << "\n";
  summary << "frames=" << times.size() << "\n";
  summary << "step=" << step << "\n";
  summary << "duration_s=" << (times.back() - times.front()) * 1e-9 << "\n";
  for (int s = -1; s <= 5; ++s) {
    const int count = state_count.count(s) ? state_count[s] : 0;
    if (count == 0) continue;
    summary << "pct_" << StateName(s) << "=" << 100.0 * count / n << "\n";
  }
  summary << "maps_seen=" << maps_seen.size() << "\n";
  summary << "maps_final=" << maps.size() << "\n";
  summary << "maps_final_detail=" << map_list.str() << "\n";
  summary << "first_ok_s=" << first_ok_s << "\n";
  if (inertial) {
    summary << "imu_init_s=" << imu_init_s << "\n";
    summary << "imu_ba2_s=" << imu_ba2_s << "\n";
  }
  if (gyro_aided) {
    // Share of frames whose motion-model prediction took its rotation from the gyro.
    summary << "pct_gyro_aided="
            << 100.0 * slam.GetTracker()->GetGyroAidedFrames() / n << "\n";
  }
  summary << "track_ms_mean=" << track_ms_total / n << "\n";

  std::ofstream(out_dir + "/summary.txt") << summary.str();
  std::cout << "\n=== summary ===\n" << summary.str() << std::flush;
  std::fflush(stdout);
  // The SLAM threads are still alive and the System destructor isn't safe to
  // run with them; everything is written, so leave without destructors.
  std::_Exit(0);
}
