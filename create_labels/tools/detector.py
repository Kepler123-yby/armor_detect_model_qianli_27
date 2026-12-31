import cv2
import numpy as np

from pathlib import Path

class Detector:
    def __init__(self):
        self.red_lower = (100, 0, 0)
        self.red_upper = (255, 180, 150)
        self.blue_lower = (0, 0, 100)
        self.blue_upper = (150, 200, 255)
        self.color_diff = 40

    # 0:蓝色；1:红色
    def inrange(self, img_path : str | Path, color_type : int = 0) -> list[np.ndarray]:
        image = cv2.imread(img_path)

        if image is None:
            raise ValueError(f"无法读取图片：{img_path}")

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        red_mask = cv2.inRange(rgb, self.red_lower, self.red_upper)
        blue_mask = cv2.inRange(rgb, self.blue_lower, self.blue_upper)

        red, blue, green = cv2.split(rgb)
        red_diff = cv2.subtract(red, cv2.max(green, blue))
        blue_diff = cv2.subtract(blue, cv2.max(red, green))

        if color_type == 0:
            mask = blue_mask
            diff = blue_diff
        elif color_type == 1:
            mask = red_mask
            diff = red_diff
        else:
            raise ValueError("颜色类型的值不合法！")

    @staticmethod
    def fit_rectangles(
        mask : np.ndarray,
        min_area : float = 500,
        max_radio : float = 8.0,
        min_fill : float = 0.30,
        max_fill : float = 0.92
    ) -> list[np.ndarray]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes : list[np.ndarray] = []
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            rect = cv2.minAreaRect(contour) # (center), (width, height), angle
            w, h = rect[1]
            if min(w, h) == 0 or max(w, h) / min(w, h) > max_radio:
                continue

            box = cv2.boxPoints(rect)

            # if not min_fill <= 

    @staticmethod
    def fill_ratio(mask : np.ndarray, box : np.ndarray) -> float:
        
