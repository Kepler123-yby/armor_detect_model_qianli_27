from tools import VideoProcessor
import argparse

parser = argparse.ArgumentParser(description="数据集处理工具")
parser.add_argument("--mode", type=str, default="split", help="运行模式")
parser.add_argument("--input", type=str, help="处理路径")

args = parser.parse_args()

def run():
    if args.mode == "split":
        video_processor = VideoProcessor()
        video_processor.process(args.input)

if __name__ == "__main__":
    run()
