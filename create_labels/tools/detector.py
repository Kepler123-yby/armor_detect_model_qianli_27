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
        red_diff = cv2.subtract(red, cv2.max(green, blue))  # 减法
        blue_diff = cv2.subtract(blue, cv2.max(red, green))

        if color_type == 0:
            mask = cv2.bitwise_and(red_mask, cv2.inRange(red_diff, self.color_diff, 255))
        elif color_type == 1:
            mask = cv2.bitwise_and(blue_mask, cv2.inRange(blue_diff, self.color_diff, 255))
        else:
            raise ValueError("颜色类型的值不合法！")

        return Detector().fit_rectangles(mask)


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

            if not min_fill <= Detector().fill_ratio(mask=mask, box=box) <= max_fill:
                continue

            boxes.append(box)

        return boxes


    @staticmethod
    def fill_ratio(mask : np.ndarray, box : np.ndarray) -> float:
        points = np.rint(box).astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(left + w, mask.shape[1]), min(top + h, mask[0])
        if left >= right or top >= bottom:
            return 0.0

        roi = mask[top:bottom, left:right]
        box_mask = np.zeros(roi.shape, dtype=np.uint8)
        cv2.fillConvexPoly(box_mask, points - np.ndarray([left, top], dtype=np.int32), 256)
        area = cv2.countNonZero(box_mask)

        if area == 0:
            return 0

        return cv2.countNonZero(cv2.bitwise_and(roi, box_mask)) / area
