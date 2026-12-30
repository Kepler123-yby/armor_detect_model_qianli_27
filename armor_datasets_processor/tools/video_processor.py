from pathlib import Path
import cv2

class VideoProcessor:
    def __init__(self) -> None:
        self.video_capture = cv2.VideoCapture()
        self.sample_fps = {"距离≈5m": 4, "距离≈2m": 6, "距离≈3m": 5}

    def process(self, video_dir : Path | str) -> None:
        video_dir = Path(video_dir)
        video_path_list : list[Path] = [video_dir] if video_dir.is_file() else list(video_dir.rglob("*.mp4"))

        all_frame = 0
        for video_path in video_path_list:
            if "__MACOSX" in video_path.parts or video_path.name.startswith("._"):
                continue

            output_dir = video_path.parent / "rgb_sampled" / video_path.stem
            frame_count = self.__process_video(video_path=video_path, output_dir = output_dir)
            all_frame += frame_count
            print(f"抽帧获得了{frame_count}张图片")
        print(f"最终获得了{all_frame}张图片")

    def __get_frame_interval(self, video_path : Path) -> int:
        video_fps = round(self.video_capture.get(cv2.CAP_PROP_FPS))
        for distance, sample_fps in self.sample_fps.items():
            if distance in str(video_path):
                if video_fps not in (60, 120):
                    raise ValueError(f"{video_path}的帧率为{video_fps} FPS，当前仅支持60或120 FPS！")
                print(f"{video_path}：{video_fps} FPS，每{video_fps // sample_fps}帧取1帧")
                return video_fps // sample_fps

        raise ValueError(f"无法从路径识别拍摄距离：{video_path}")

    def __process_video(self, video_path : Path, output_dir : Path) -> int:
        if not self.video_capture.open(str(video_path)):
            raise ValueError(f"无法打开当前视频：{video_path}")

        try:
            frame_interval = self.__get_frame_interval(video_path.absolute())
            output_dir.mkdir(parents=True, exist_ok=True)
            if any(output_dir.glob("*.jpg")):
                raise FileExistsError(f"{output_dir}已有图片，请检查输出目录！")

            frame_index = 0
            frame_count = 0
            while self.video_capture.grab():
                if frame_index % frame_interval == 0:
                    ret, frame = self.video_capture.retrieve()
                    if not ret:
                        raise ValueError(f"{video_path}第{frame_index}帧解码失败！")

                    save_path = output_dir / f"{frame_index:06d}.jpg"
                    if not cv2.imwrite(str(save_path), frame):
                        raise IOError(f"无法保存图片：{save_path}")
                    frame_count += 1

                frame_index += 1

            return frame_count
        finally:
            self.video_capture.release()
