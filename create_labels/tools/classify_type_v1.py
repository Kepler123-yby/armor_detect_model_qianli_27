import cv2
import numpy as np

class ClassifyType:
    def __init__(self) -> None:
        self.red_lower = (100, 0, 0)
        self.red_upper = (255, 180, 150)
        self.blue_lower = (0, 0, 100)
        self.blue_upper = (150, 200, 255)
        self.color_diff = 40

    def inrange(self, image : np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """输入 OpenCV 读取的 BGR 图片，依次返回红色、蓝色二值掩码。"""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        red_mask = cv2.inRange(rgb, self.red_lower, self.red_upper)
        blue_mask = cv2.inRange(rgb, self.blue_lower, self.blue_upper)

        # 主通道需明显高于另外两个通道，过滤灰色背景和紫色像素。
        red, green, blue = cv2.split(rgb)
        red_diff = cv2.subtract(red, cv2.max(green, blue))
        blue_diff = cv2.subtract(blue, cv2.max(red, green))
        red_mask = cv2.bitwise_and(red_mask, cv2.inRange(red_diff, self.color_diff, 255))
        blue_mask = cv2.bitwise_and(blue_mask, cv2.inRange(blue_diff, self.color_diff, 255))

        return red_mask, blue_mask

    @staticmethod
    def fill_ratio(mask : np.ndarray, box : np.ndarray) -> float:
        """计算旋转矩形在图像内可见部分的同色像素占比。"""
        points = np.rint(box).astype(np.int32)
        x, y, w, h = cv2.boundingRect(points)
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x + w, mask.shape[1]), min(y + h, mask.shape[0])
        if left >= right or top >= bottom:
            return 0.0

        roi = mask[top:bottom, left:right]
        box_mask = np.zeros(roi.shape, dtype=np.uint8)
        cv2.fillConvexPoly(box_mask, points - np.array([left, top], dtype=np.int32), 255)
        area = cv2.countNonZero(box_mask)
        if area == 0:
            return 0.0

        return cv2.countNonZero(cv2.bitwise_and(roi, box_mask)) / area

    @staticmethod
    def fit_rectangles(mask : np.ndarray, min_area : float = 500, max_ratio : float = 8.0,
                       min_fill : float = 0.50, max_fill : float = 0.92) -> list[np.ndarray]:
        """按轮廓面积、长短边比和颜色填充率筛选，返回每个候选框的四个顶点。"""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            rect = cv2.minAreaRect(contour)
            w, h = rect[1]
            if min(w, h) == 0 or max(w, h) / min(w, h) > max_ratio:
                continue

            box = cv2.boxPoints(rect)
            # 闭运算会填补空隙，填充率用原始颜色掩码计算。
            if not min_fill <= ClassifyType.fill_ratio(mask, box) <= max_fill:
                continue

            boxes.append(box)

        return boxes

if __name__ == "__main__":
    classify = ClassifyType()
    img_path = "assets/新装甲板视频素材-无声音/焦距15mm、距离≈5m、相机高度≈60cm平视/红方/1号/rgb_sampled/1/000000.jpg"
    img = cv2.imread(img_path)
    red_mask, blue_mask = classify.inrange(img)
    if "红方" in img_path:
        mask = red_mask
        boxes = classify.fit_rectangles(mask)
    else:
        mask = blue_mask
        boxes = classify.fit_rectangles(mask)

    for box in boxes:
        points = np.rint(box).astype(np.int32)
        cv2.polylines(img, [points], True, (0, 255, 0), 2)

    cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Result", 640, 480)
    while True:
        cv2.imshow("Result", img)
        if cv2.waitKey(1) == ord('q'):
            break

    cv2.destroyAllWindows()
