import pandas as pd
import os
from pathlib import Path
import cv2
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import logging
import re
from ultralytics import YOLO
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from constraintsDB import CONSTRAINTS_DB, SUBCLASS_TO_FESTIVAL, FEATURE_DISPLAY_NAMES
import math
from dotenv import load_dotenv
import json

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Setup logger
logger = logging.getLogger(__name__)

LABEL_ALIASES = {
    "dan cong coung-tuoch coung-thom": "dan cong coung-touch coung-thom",
    "dan thuyen ro niet ek": "dan thuyen ro-niet-ek",
    "ok om bok": "ok bom boc",
}


def normalize_label(label):
    key = " ".join(label.casefold().split())
    return LABEL_ALIASES.get(key, key)


RULE_LABELS = {
    normalize_label(label)
    for rules in CONSTRAINTS_DB.values()
    for _, labels, *_ in rules
    for label in labels
}


# Số giây tối đa chờ Gemini trong một lượt. Quá hạn thì backend dùng phương án dự phòng.
LLM_TIMEOUT = 8


def llm_text(message) -> str:
    """
    Lấy phần chữ trong câu trả lời của LLM.
    Gemini có lúc trả content là chuỗi, có lúc là danh sách các phần (chuỗi hoặc dict có 'text').
    """
    content = message.content
    if not isinstance(content, str):
        content = "".join(
            part if isinstance(part, str) else part.get("text") or ""
            for part in content
        )
    content = content.strip()
    if not content:
        raise ValueError("LLM trả về nội dung rỗng")
    return content

# ==========================================
# PHẦN 1: YOLO PIPELINE 
# ==========================================

class YOLOCSVPipeline:
    def __init__(self, model_path, csv_path):
        """
        Pipeline để detect object bằng YOLO và map với CSV

        Args:
            model_path: Đường dẫn đến model YOLO
            csv_path: Đường dẫn đến file CSV mapping
        """
        self.model = YOLO(model_path, task="detect")
        # Chạy thử một lần: thiếu gói openvino hay file mô hình hỏng thì báo ngay lúc khởi động,
        # và người dùng đầu tiên không phải chờ nạp mô hình.
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
        self.mapping_df = pd.read_csv(csv_path)

        # Chuẩn hóa tên cột
        self.mapping_df.columns = self.mapping_df.columns.str.strip()
        self.mapping_labels = self.mapping_df['SubClass'].map(normalize_label, na_action='ignore')

        logger.info(f"YOLO model loaded: {model_path}, CSV: {csv_path} ({len(self.mapping_df)} rows)")

    def predict_and_map(self, image_path, confidence_threshold=0.5, show_image=True):
        """
        Detect object và map với CSV
        """
        # 1. YOLO Predict
        results = self.model.predict(image_path, verbose=False)

        detected_items = []  # Lưu cả class_name VÀ confidence
        matched_results = []

        for result in results:
            if show_image:
                result.show()
            boxes = result.boxes

            if boxes is not None:
                for box in boxes:
                    confidence = float(box.conf)

                    # Chỉ lấy detection có confidence >= threshold
                    if confidence >= confidence_threshold:
                        class_id = int(box.cls)
                        class_name = result.names[class_id]

                        # ✅ Lưu CẢ class_name VÀ confidence tương ứng
                        detected_items.append({
                            'class_name': class_name,
                            'confidence': confidence
                        })

        # 2. Map với CSV
        for item in detected_items:
            detected_class = item['class_name']
            conf = item['confidence']  # ✅ Lấy confidence tương ứng

            matches = self.mapping_df[self.mapping_labels == normalize_label(detected_class)]

            if not matches.empty:
                for _, row in matches.iterrows():
                    matched_results.append({
                        'detected_subclass': detected_class,
                        'mapped_subclass': row['SubClass'],
                        'class': row['Class'],
                        'text': row['Text'],
                        'confidence': conf  # ✅ Dùng confidence đúng
                    })
            else:
                # Không tìm thấy mapping
                matched_results.append({
                    'detected_subclass': detected_class,
                    'mapped_subclass': None,
                    'class': None,
                    'text': None,
                    'confidence': conf  # ✅ Dùng confidence đúng
                })

        return matched_results

    def process_single_image(self, image_path, show_unmapped=False):
        """Xử lý 1 ảnh và hiển thị kết quả"""
        logger.debug(f"Processing image: {os.path.basename(image_path)}")
        results = self.predict_and_map(image_path)
        if not results:
            logger.warning("No objects detected")
            return None
        logger.debug(f"Detected {len(results)} object(s)")
        return results

    def process_folder(self, image_folder, output_csv='results.csv', confidence_threshold=0.5):
        """Xử lý tất cả ảnh trong thư mục"""
        logger.info(f"Processing folder: {image_folder}")

        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(image_folder).glob(f'*{ext}'))
            image_files.extend(Path(image_folder).glob(f'*{ext.upper()}'))

        if not image_files:
            logger.warning("No images found")
            return None

        logger.info(f"Found {len(image_files)} images")
        all_results = []

        for img_path in image_files:
            results = self.predict_and_map(str(img_path), confidence_threshold)
            for result in results:
                result['image'] = os.path.basename(str(img_path))
                all_results.append(result)

        df = pd.DataFrame(all_results)
        df_mapped = df[df['mapped_subclass'].notna()].copy()
        df_mapped = df_mapped.sort_values(['image', 'confidence'], ascending=[True, False])
        df_mapped.to_csv(output_csv, index=False, encoding='utf-8-sig')

        logger.info(f"Completed: {len(all_results)} detections, {len(df_mapped)} mapped, saved to {output_csv}")
        return df_mapped

    def get_info_by_subclass(self, subclass_name):
        """
        Tra cứu thông tin từ SubClass
        """
        matches = self.mapping_df[self.mapping_labels == normalize_label(subclass_name)]

        if matches.empty:
            return None

        return matches[['Text', 'Class', 'SubClass']].to_dict('records')

    def draw_detections(self, frame, detections_data):
        """
        Vẽ bounding box và thông tin lên frame

        Args:
            frame: Frame cần vẽ
            detections_data: Danh sách detection với boxes và thông tin

        Returns:
            frame đã được vẽ
        """
        annotated_frame = frame.copy()

        for det in detections_data:
            # Lấy thông tin bounding box
            box = det['box']  # [x1, y1, x2, y2]
            confidence = det['confidence']
            label = det['label']

            # Chuyển đổi tọa độ
            x1, y1, x2, y2 = map(int, box)

            # Màu sắc (xanh lá cho mapped, vàng cho unmapped)
            color = (0, 255, 0) if det.get('mapped', False) else (0, 255, 255)

            # Vẽ bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Chuẩn bị text
            text = f"{label} {confidence:.2f}"

            # Tính kích thước text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )

            # Vẽ background cho text
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                color,
                -1
            )

            # Vẽ text
            cv2.putText(
                annotated_frame,
                text,
                (x1, y1 - 5),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )

            # Vẽ thêm thông tin Class nếu có mapping
            if det.get('mapped', False) and det.get('class_name'):
                class_text = f"{det['class_name']}"
                cv2.putText(
                    annotated_frame,
                    class_text,
                    (x1, y2 + 20),
                    font,
                    0.5,
                    color,
                    1
                )

        return annotated_frame

    def predict_and_map_with_boxes(self, frame, confidence_threshold=0.5):
        """
        Detect object, map với CSV và trả về cả thông tin boxes

        Args:
            frame: Frame hoặc đường dẫn ảnh
            confidence_threshold: Ngưỡng confidence

        Returns:
            List các detection với boxes và mapping info
        """
        # YOLO Predict - đảm bảo không cache
        results = self.model.predict(frame, verbose=False, save=False, stream=False)

        detections_data = []

        for result in results:
            boxes = result.boxes

            if boxes is not None:
                for box in boxes:
                    confidence = float(box.conf)

                    if confidence >= confidence_threshold:
                        class_id = int(box.cls)
                        class_name = result.names[class_id]

                        # Lấy tọa độ bounding box
                        xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]

                        # Map với CSV
                        matches = self.mapping_df[self.mapping_labels == normalize_label(class_name)]

                        if not matches.empty:
                            row = matches.iloc[0]
                            detection = {
                                'box': xyxy,
                                'confidence': confidence,
                                'label': row['SubClass'],
                                'class_name': row['Class'],
                                'text': row['Text'],
                                'detected_subclass': class_name,
                                'mapped': True
                            }
                        else:
                            detection = {
                                'box': xyxy,
                                'confidence': confidence,
                                'label': class_name,
                                'class_name': None,
                                'text': None,
                                'detected_subclass': class_name,
                                'mapped': False
                            }

                        detections_data.append(detection)

        return detections_data

    def process_video_with_output(self, video_path, output_path=None,
                                top_k=5, top_n_classes=3, confidence_threshold=0.5,
                                fps_detect=1, max_duration=15,
                                output_fps=None, save_frames=False,
                                output_folder='video_frames'):
        """
        Xử lý video, lưu video kết quả với bounding box và tổng hợp thống kê

        Args:
            video_path: Đường dẫn video input
            output_path: Đường dẫn video output (None = tự động tạo)
            top_k: Số lượng top objects (SubClass)
            top_n_classes: Số lượng top Classes có nhiều object nhất
            confidence_threshold: Ngưỡng confidence
            fps_detect: Số frame/giây để chạy detection (1 = detect mỗi giây)
            max_duration: Thời lượng tối đa xử lý (giây)
            output_fps: FPS của video output (None = giữ nguyên FPS gốc)
            save_frames: Có lưu frames đã extract không
            output_folder: Thư mục lưu frames

        Returns:
            dict: Kết quả tổng hợp
        """
        print(f"\n{'='*70}")
        print(f"🎥 BẮT ĐẦU XỬ LÝ VIDEO VỚI LƯU KẾT QUẢ")
        print(f"{'='*70}")
        print(f"📹 Video: {os.path.basename(video_path)}")

        # ========== MỞ VIDEO ==========
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Không thể mở video!")
            return None

        # Lấy thông tin video
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / video_fps

        print(f"\n📊 Thông tin video:")
        print(f"├─ Kích thước: {width}x{height}")
        print(f"├─ FPS gốc: {video_fps:.2f}")
        print(f"├─ Tổng frames: {total_frames}")
        print(f"└─ Thời lượng: {duration:.2f} giây")


        if output_fps is None:
            output_fps = video_fps

        # Tạo VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        if output_path is not None:
            out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))

        print(f"\n📹 Video output:")
        print(f"├─ Đường dẫn: {output_path}")
        print(f"├─ FPS: {output_fps:.2f}")
        print(f"└─ Detect rate: {fps_detect} frame/giây")

        # Tính toán
        process_duration = min(duration, max_duration)
        frame_interval = int(video_fps / fps_detect)
        total_process_frames = int(process_duration * video_fps)

        print(f"\n⚙️ Cấu hình xử lý:")
        print(f"├─ Xử lý {process_duration:.2f}s / {duration:.2f}s")
        print(f"├─ Tổng frames sẽ xử lý: {total_process_frames}")
        print(f"└─ Detection mỗi {frame_interval} frames")

        # Tạo thư mục lưu frames nếu cần
        if save_frames:
            os.makedirs(output_folder, exist_ok=True)

        # ========== XỬ LÝ VIDEO ==========
        print(f"\n{'─'*60}")
        print("🔄 BẮT ĐẦU XỬ LÝ")
        print(f"{'─'*60}\n")

        all_detections = []
        frame_results = []
        current_detections = []  # Lưu detection hiện tại để áp dụng cho frames giữa

        frame_count = 0
        detect_count = 0

        while frame_count < total_process_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Kiểm tra xem có cần chạy detection không
            should_detect = (frame_count % frame_interval == 0)

            if should_detect:
                # Chạy detection
                current_detections = self.predict_and_map_with_boxes(
                    frame, confidence_threshold
                )
                detect_count += 1

                # Lưu kết quả
                time_stamp = frame_count / video_fps
                frame_results.append({
                    'frame': frame_count,
                    'time': time_stamp,
                    'detections': current_detections,
                    'count': len(current_detections)
                })

                # Thêm vào all_detections
                all_detections.extend(current_detections)

                # In progress
                if detect_count % 5 == 0 or detect_count == 1:
                    print(f"⏳ Đã detect {detect_count} frames - "
                        f"Tìm thấy {len(current_detections)} objects tại {time_stamp:.1f}s")

                # Lưu frame nếu cần
                if save_frames:
                    frame_filename = f"frame_{detect_count:04d}_at_{time_stamp:.2f}s.jpg"
                    frame_path = os.path.join(output_folder, frame_filename)
                    cv2.imwrite(frame_path, frame)

            # Vẽ bounding box (sử dụng detection gần nhất)
            annotated_frame = self.draw_detections(frame, current_detections)

            # Thêm thông tin timestamp
            timestamp_text = f"Time: {frame_count/video_fps:.2f}s | Objects: {len(current_detections)}"
            cv2.putText(
                annotated_frame,
                timestamp_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # Ghi frame vào video output
            if output_path is not None:
                out.write(annotated_frame)

            frame_count += 1

        # Đóng video
        cap.release()
        if output_path is not None:
            out.release()

        print(f"\n✅ Đã xử lý {frame_count} frames")
        print(f"✅ Đã chạy detection trên {detect_count} frames")
        print(f"💾 Video đã lưu: {output_path}")

        # ========== TỔNG HỢP THỐNG KÊ ==========
        print(f"\n{'─'*60}")
        print("📊 TỔNG HỢP KẾT QUẢ")
        print(f"{'─'*60}")

        if all_detections:
            # Đếm các detection (chỉ những cái đã map)
            mapped_detections = [d for d in all_detections if d['mapped']]

            if mapped_detections:
                subclass_counter = Counter()
                class_counter = Counter()
                class_object_counter = Counter()  # Đếm tổng số object cho mỗi Class
                confidence_dict = {}
                class_confidence_dict = {}  # Lưu confidence cho mỗi Class

                for det in mapped_detections:
                    subclass = det['label']
                    main_class = det['class_name']

                    subclass_counter[subclass] += 1
                    class_counter[main_class] += 1
                    class_object_counter[main_class] += 1  # Đếm mỗi object thuộc Class

                    # Lưu confidence cho SubClass
                    if subclass not in confidence_dict:
                        confidence_dict[subclass] = []
                    confidence_dict[subclass].append(det['confidence'])

                    # Lưu confidence cho Class
                    if main_class not in class_confidence_dict:
                        class_confidence_dict[main_class] = []
                    class_confidence_dict[main_class].append(det['confidence'])

                # Tính confidence trung bình cho SubClass
                avg_confidence = {k: np.mean(v) for k, v in confidence_dict.items()}

                # Tính confidence trung bình cho Class
                class_avg_confidence = {k: np.mean(v) for k, v in class_confidence_dict.items()}

                print(f"\n📈 Thống kê tổng quan:")
                print(f"├─ Tổng detections: {len(all_detections)}")
                print(f"├─ Đã mapping: {len(mapped_detections)}")
                print(f"├─ SubClass unique: {len(subclass_counter)}")
                print(f"└─ Class unique: {len(class_counter)}")

                # ========== TOP K OBJECTS (SUBCLASS) ==========
                print(f"\n{'─'*60}")
                print(f"🏆 TOP {top_k} OBJECTS (SUBCLASS) XUẤT HIỆN NHIỀU NHẤT")
                print(f"{'─'*60}")

                top_results = []
                for i, (subclass, count) in enumerate(subclass_counter.most_common(top_k), 1):
                    info = self.mapping_df[
                        self.mapping_df['SubClass'] == subclass
                    ].iloc[0]

                    frequency = (count / detect_count) * 100

                    result_item = {
                        'rank': i,
                        'subclass': subclass,
                        'class': info['Class'],
                        'text': info['Text'],
                        'appearances': count,
                        'total_detections': detect_count,
                        'frequency': frequency,
                        'avg_confidence': avg_confidence[subclass]
                    }

                    top_results.append(result_item)

                    print(f"\n🥇 TOP {i}: {subclass}")
                    print(f"   ├─ Class: {info['Class']}")
                    print(f"   ├─ Xuất hiện: {count}/{detect_count} frames ({frequency:.1f}%)")
                    print(f"   └─ Confidence TB: {avg_confidence[subclass]:.2%}")

                # ========== TOP N CLASSES CÓ NHIỀU OBJECT NHẤT ==========
                print(f"\n{'─'*60}")
                print(f"🏆 TOP {top_n_classes} CLASSES CÓ NHIỀU OBJECT NHẤT")
                print(f"{'─'*60}")

                top_classes = []
                for i, (main_class, total_objects) in enumerate(class_object_counter.most_common(top_n_classes), 1):
                    # Tìm các SubClass thuộc Class này
                    subclasses_in_class = []
                    for subclass, count in subclass_counter.items():
                        info = self.mapping_df[
                            self.mapping_df['SubClass'] == subclass
                        ].iloc[0]
                        if info['Class'] == main_class:
                            subclasses_in_class.append({
                                'subclass': subclass,
                                'count': count
                            })

                    # Sắp xếp SubClass theo số lượng
                    subclasses_in_class.sort(key=lambda x: x['count'], reverse=True)

                    class_frequency = (total_objects / len(mapped_detections)) * 100

                    class_item = {
                        'rank': i,
                        'class': main_class,
                        'total_objects': total_objects,
                        'unique_subclasses': len(subclasses_in_class),
                        'subclasses': subclasses_in_class,
                        'frequency': class_frequency,
                        'avg_confidence': class_avg_confidence[main_class]
                    }

                    top_classes.append(class_item)

                    print(f"\n🏅 TOP {i}: {main_class}")
                    print(f"   ├─ Tổng số objects: {total_objects}")
                    print(f"   ├─ Tỷ lệ: {class_frequency:.1f}% trong tổng số detections")
                    print(f"   ├─ Số SubClass khác nhau: {len(subclasses_in_class)}")
                    print(f"   ├─ Confidence TB: {class_avg_confidence[main_class]:.2%}")
                    print(f"   └─ Chi tiết SubClass:")

                    # Hiển thị top 3 SubClass của Class này
                    for j, sub_item in enumerate(subclasses_in_class[:3], 1):
                        print(f"       {j}. {sub_item['subclass']}: {sub_item['count']} objects")

                    if len(subclasses_in_class) > 3:
                        print(f"       ... và {len(subclasses_in_class) - 3} SubClass khác")

                # ========== THỐNG KÊ THEO THỜI GIAN ==========
                print(f"\n{'─'*60}")
                print("📈 PHÂN BỐ THEO THỜI GIAN")
                print(f"{'─'*60}")

                # Chia video thành các khoảng thời gian
                time_segments = 5  # Chia thành 5 phần
                segment_duration = process_duration / time_segments

                time_distribution = []
                for seg in range(time_segments):
                    start_time = seg * segment_duration
                    end_time = (seg + 1) * segment_duration

                    # Đếm detections trong khoảng thời gian này
                    segment_detections = 0
                    for frame_result in frame_results:
                        if start_time <= frame_result['time'] < end_time:
                            segment_detections += frame_result['count']

                    time_distribution.append({
                        'segment': seg + 1,
                        'start': start_time,
                        'end': end_time,
                        'detections': segment_detections
                    })

                    print(f"   Phút {start_time:.1f}-{end_time:.1f}s: {segment_detections} objects")

                # Tạo summary đầy đủ
                summary = {
                    'video_info': {
                        'input_path': video_path,
                        'output_path': output_path,
                        'duration': duration,
                        'processed_duration': process_duration,
                        'total_frames': frame_count,
                        'detected_frames': detect_count,
                        'resolution': f"{width}x{height}",
                        'fps': video_fps,
                        'output_fps': output_fps
                    },
                    'detection_summary': {
                        'total_detections': len(all_detections),
                        'mapped_detections': len(mapped_detections),
                        'unique_subclasses': len(subclass_counter),
                        'unique_classes': len(class_counter)
                    },
                    'top_objects': top_results,  # Top k objects (SubClass)
                    'top_classes': top_classes,  # Top n Classes có nhiều object nhất
                    'time_distribution': time_distribution,
                    'frame_details': frame_results,
                    'yolo_detections': all_detections

                }

                print(f"\n{'='*70}")
                print("✅ HOÀN THÀNH!")
                print(f"{'='*70}")

                return summary

        print("\n❌ Không phát hiện object nào!")
        return None
    
    def process_video(self, video_path, confidence_threshold=0.5, fps_detect=1):
        """Xử lý video và trả về list ObjectDetection (Dùng cho Bayesian Classifier)"""
        logger.info(f"Processing video: {video_path}")

        if not os.path.exists(video_path):
            logger.error(f"File not found: {video_path}")
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Không mở được video")

        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if video_fps <= 0:
            logger.warning(f"Invalid FPS ({video_fps}), using default 30")
            video_fps = 30

        frame_interval = max(1, int(video_fps / fps_detect))
        all_objects = []
        frame_count = 0
        detected_frames = 0

        # grab() chỉ giải mã; những khung hình không dùng đến thì khỏi chuyển sang ảnh màu
        while cap.grab():
            if frame_count % frame_interval == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                raw_dets = self.predict_and_map_with_boxes(frame, confidence_threshold)

                subclass_groups = {}
                for d in raw_dets:
                    if d['mapped'] or normalize_label(d['label']) in RULE_LABELS:
                        lbl = d['label']
                        if lbl not in subclass_groups:
                            subclass_groups[lbl] = {'confs': [], 'boxes': []}
                        subclass_groups[lbl]['confs'].append(d['confidence'])
                        subclass_groups[lbl]['boxes'].append(d['box'])

                time_stamp = frame_count / video_fps

                for sub, data in subclass_groups.items():
                    obj = ObjectDetection(
                        subclass=sub,
                        confidence=np.mean(data['confs']),
                        frame_id=frame_count,
                        time_stamp=time_stamp,
                        count=len(data['boxes']),
                        bboxs=data['boxes']
                    )
                    all_objects.append(obj)

                detected_frames += 1

            frame_count += 1

        cap.release()
        if detected_frames == 0:
            raise ValueError("Video không có khung hình nào đọc được")

        unique_subclasses = set(obj.subclass for obj in all_objects)
        logger.info(f"Video processed: {detected_frames} frames, {len(all_objects)} objects, {len(unique_subclasses)} unique subclasses")

        return all_objects

    def process_image(self, image_path, confidence_threshold=0.5):
        """Xử lý ảnh đơn và trả về list ObjectDetection"""
        logger.info(f"Processing image: {image_path}")

        raw_dets = self.predict_and_map_with_boxes(image_path, confidence_threshold)

        subclass_groups = {}
        for d in raw_dets:
            if d['mapped'] or normalize_label(d['label']) in RULE_LABELS:
                lbl = d['label']
                if lbl not in subclass_groups:
                    subclass_groups[lbl] = {'confs': [], 'boxes': []}
                subclass_groups[lbl]['confs'].append(d['confidence'])
                subclass_groups[lbl]['boxes'].append(d['box'])

        all_objects = []
        for sub, data in subclass_groups.items():
            obj = ObjectDetection(
                subclass=sub,
                confidence=np.mean(data['confs']),
                frame_id=0,
                time_stamp=0.0,
                count=len(data['boxes']),
                bboxs=data['boxes']
            )
            all_objects.append(obj)

        unique_subclasses = set(obj.subclass for obj in all_objects)
        logger.info(f"Image processed: {len(all_objects)} objects, {len(unique_subclasses)} unique subclasses")

        return all_objects


# # Định nghĩa cấu trúc dữ liệu
# class ObjectDetection:
#     def __init__(self, subclass, confidence, frame_id, time_stamp, count, bboxs):
#         self.subclass = subclass          # e.g., "binh_bong_dua"
#         self.confidence = confidence      # trung bình các confidence trong frame
#         self.frame_id = frame_id          # số thứ tự frame
#         self.time_stamp = time_stamp      # thời gian (giây)
#         self.count = count        # số lần subclass xuất hiện trong frame
#         self.bboxs = bboxs                # danh sách bounding box (list of [x1, y1, x2, y2])
#     def __repr__(self):
#         return (f"ObjectDetection(subclass='{self.subclass}', "
#                 f"confidence={self.confidence:.2f}, "
#                 f"frame_id={self.frame_id}, "
#                 f"time_stamp={self.time_stamp:.2f}, "
#                 f"count={self.count}, "
                # f"bboxs={self.bboxs})")

# Database ràng buộc: dict[lễ_hội] = list[ràng_buộc]
# Mỗi ràng_buộc là tuple (type, params, is_hard, weight, threshold)
# Ví dụ: ("is_presence", ["binh_bong_dua", "hoa_sen"], True, 1.0, None)  # Hard, phải có cả hai
# ("at_least", ["binh_bong_dua"], True, 1.0, 10)  # Hard, ít nhất 10 instances
# ("is_on", ["bong_dua", "trai_dua"], False, 0.5, None)  # Soft, weight 0.5 nếu "bong_dua" on "trai_dua" (có thể dùng spatial check)
# ("confidence_min", ["all"], True, 1.0, 0.7)  # Hard, avg confidence >=0.7

# ==========================================
# CẤU HÌNH TOÀN CỤC (Từ PSEUDO)
# ==========================================
GLOBAL_CONFIG = {
    "T_high": 0.82,    # Ngưỡng tin cậy cao để chọn ứng viên ngay
    "T_low": 0.55,     # Ngưỡng thấp nhất để xem xét (loại bỏ logit=0 có sigmoid=0.5)
    "delta": 0.25,     # Chênh lệch tối đa cho phép so với conf_max
    "T_out": 0.82,     # Ngưỡng quyết định cuối cùng (sau khi hỏi user)
    "max_candidates": 3  # Số lượng candidates tối đa
}

UNCERTAINTY_RULES = {
    "chắc có": 0.85,
    "có": 1.0,
    "hình như có": 0.6,
    "có lẽ có": 0.55,
    "chắc không": 0.35,
    "không": 0.0,
    "hình như không": 0.45,
    "có lẽ không": 0.4
}

# ==========================================
# CÁC HÀM TOÁN HỌC BỔ TRỢ
# ==========================================
def clip_confidence(p):
    """Giới hạn p trong khoảng (epsilon, 1-epsilon) để tránh log(0)"""
    eps = 1e-6
    if p < eps: p = eps
    if p > 1 - eps: p = 1 - eps
    return p

def logit(p):
    """Chuyển đổi xác suất p sang không gian Logit (Log-odds)"""
    p = clip_confidence(p)
    return math.log(p / (1 - p))

def sigmoid(x):
    """Chuyển đổi ngược từ Logit sang xác suất [0, 1]"""
    return 1 / (1 + math.exp(-x))

# ==========================================
# CLASS DATA STRUCTURE
# ==========================================
class ObjectDetection:
    def __init__(self, subclass, confidence, frame_id, time_stamp, count, bboxs):
        self.subclass = subclass          # e.g., "binh_bong_dua"
        self.confidence = confidence      # trung bình các confidence trong frame
        self.frame_id = frame_id          # số thứ tự frame
        self.time_stamp = time_stamp      # thời gian (giây)
        self.count = count                # số lần subclass xuất hiện trong frame
        self.bboxs = bboxs                # danh sách bounding box [x1, y1, x2, y2]
    
    def __repr__(self):
        return f"<Obj: {self.subclass}, Conf: {self.confidence:.2f}, Count: {self.count}>"


# ==========================================
# PHẦN 2: BAYESIAN REASONING CORE (LOGIT + ADDITIVE ONLY)
# ==========================================
class BayesianFestivalClassifier:
    def __init__(self, api_key, model="gemini-3.5-flash-lite"):
        self.api_key = api_key
        # Không có khóa thì vẫn chạy được: câu hỏi soạn sẵn, câu trả lời đọc từ các nút bấm
        self.llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, max_retries=3, temperature=0) if api_key else None
        self.llm_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gemini")

    def _ask_llm(self, prompt):
        """
        Hỏi Gemini và trả về JSON trong câu trả lời.
        Chờ tối đa LLM_TIMEOUT giây, vì khi hết quota hay mạng chậm thư viện có thể thử lại rất lâu.
        """
        if self.llm is None:
            raise RuntimeError("Chưa có GEMINI_API_KEY")
        message = self.llm_pool.submit(self.llm.invoke, prompt).result(timeout=LLM_TIMEOUT)
        return JsonOutputParser().parse(llm_text(message))

    def _index_detections(self, detections):
        by_subclass = defaultdict(list)
        by_frame = defaultdict(list)
        for d in detections:
            by_subclass[normalize_label(d.subclass)].append(d)
            by_frame[d.frame_id].append(d)
        return by_subclass, by_frame

    def _check_is_on(self, top_sub, bot_sub, by_subclass, by_frame):
        relevant_frames = {d.frame_id for d in by_subclass.get(top_sub, ())} & {
            d.frame_id for d in by_subclass.get(bot_sub, ())
        }
        for fid in relevant_frames:
            tops = [d for d in by_frame[fid] if normalize_label(d.subclass) == top_sub]
            bots = [d for d in by_frame[fid] if normalize_label(d.subclass) == bot_sub]
            for t in tops:
                for b in bots:
                    for box_t in t.bboxs:
                        for box_b in b.bboxs:
                            x_overlap = max(0, min(box_t[2], box_b[2]) - max(box_t[0], box_b[0]))
                            width_t = box_t[2] - box_t[0]
                            vertical_gap = box_b[1] - box_t[3]
                            if width_t > 0 and (x_overlap/width_t) > 0.3 and -50 <= vertical_gap <= 50:
                                return True
        return False

    def check_constraints(self, rule, by_subclass, by_frame):
        ctype, params, is_hard, weight, threshold = rule
        params = [normalize_label(param) for param in params]
        satisfied = False
        if ctype == "is_presence":
            satisfied = len([p for p in params if p not in by_subclass]) == 0
        elif ctype == "is_presence_in_frame":
            for fid, dets in by_frame.items():
                subs = {normalize_label(d.subclass) for d in dets}
                if all(p in subs for p in params):
                    satisfied = True; break
        elif ctype == "at_least":
            total = sum(sum(d.count for d in by_subclass[p]) for p in params if p in by_subclass)
            satisfied = total >= (threshold or 1)
        elif ctype == "at_least_in_frame":
            for fid, dets in by_frame.items():
                cnt = sum(d.count for d in dets if normalize_label(d.subclass) in params)
                if cnt >= (threshold or 1):
                    satisfied = True; break
        elif ctype == "confidence_min":
            target = list(by_subclass.keys()) if "all" in params else [p for p in params if p in by_subclass]
            
            total_weighted_conf = 0
            total_count = 0
            
            for s in target:
                for d in by_subclass[s]:
                    total_weighted_conf += d.confidence * d.count
                    total_count += d.count
            
            if total_count > 0:
                avg = total_weighted_conf / total_count
                satisfied = avg >= (threshold or 0)
            else:
                satisfied = False
        elif ctype == "is_on" and len(params) == 2:
            satisfied = self._check_is_on(params[0], params[1], by_subclass, by_frame)
        return satisfied

    def calculate_initial_logits(self, detections):
        """Tính toán Bayesian logits từ detections"""
        logger.info(f"Calculating Bayesian logits for {len(detections)} detections")

        by_subclass, by_frame = self._index_detections(detections)
        logger.debug(f"Unique subclasses: {list(by_subclass.keys())}")

        festival_logits = {}
        festival_unsatisfied = defaultdict(list)
        festival_satisfied = defaultdict(list)

        for festival, rules in CONSTRAINTS_DB.items():
            current_logit = 0.0

            for rule in rules:
                is_satisfied = self.check_constraints(rule, by_subclass, by_frame)
                weight = rule[3]
                if is_satisfied:
                    current_logit += weight
                    festival_satisfied[festival].append(rule)
                else:
                    festival_unsatisfied[festival].append(rule)

            festival_logits[festival] = current_logit

        # Log top 3 festivals
        sorted_logits = sorted(festival_logits.items(), key=lambda x: x[1], reverse=True)[:3]
        top_info = ", ".join([f"{f}:{sigmoid(l):.2%}" for f, l in sorted_logits])
        logger.info(f"Top 3 festivals: {top_info}")

        return festival_logits, festival_unsatisfied, festival_satisfied
    
    def get_top_3_with_constraints(self, festival_logits, festival_satisfied, festival_unsatisfied):
        """
        Lấy top 3 lễ hội có confidence cao nhất kèm theo chi tiết ràng buộc.
        
        Returns:
            List[dict]: Top 3 lễ hội với satisfied/unsatisfied constraints
        """
        festival_probs = {f: sigmoid(l) for f, l in festival_logits.items()}
        
        # Sắp xếp theo confidence giảm dần
        sorted_festivals = sorted(festival_probs.items(), key=lambda x: x[1], reverse=True)[:3]
        
        result = []
        for festival, confidence in sorted_festivals:
            # Chuyển đổi rules thành format dễ đọc
            satisfied_rules = []
            for rule in festival_satisfied.get(festival, []):
                satisfied_rules.append({
                    "type": rule[0],
                    "params": rule[1],
                    "is_hard": rule[2],
                    "weight": rule[3],
                    "threshold": rule[4],
                    "satisfied": True
                })
            
            unsatisfied_rules = []
            for rule in festival_unsatisfied.get(festival, []):
                unsatisfied_rules.append({
                    "type": rule[0],
                    "params": rule[1],
                    "is_hard": rule[2],
                    "weight": rule[3],
                    "threshold": rule[4],
                    "satisfied": False
                })
            
            result.append({
                "festival": festival,
                "confidence": round(confidence, 4),
                "satisfied": satisfied_rules,
                "unsatisfied": unsatisfied_rules
            })
        
        return result

    def select_candidates(self, festival_logits):
        # Nếu tất cả logit <= 0 → không có bằng chứng → trả về rỗng
        if all(l <= 0 for l in festival_logits.values()):
            return []
        
        festival_probs = {f: sigmoid(l) for f, l in festival_logits.items()}
        if not festival_probs: return []
        max_prob = max(festival_probs.values())
        candidates = []
        
        #print(f"\nBẢNG XẾP HẠNG BAN ĐẦU:")
        # for f, p in sorted(festival_probs.items(), key=lambda x: x[1], reverse=True):
        #     print(f"   - {f}: {p:.2%} (Logit: {festival_logits[f]:.2f})")

        for f, p in festival_probs.items():
            if p >= GLOBAL_CONFIG["T_high"]: candidates.append(f)
            elif p >= GLOBAL_CONFIG["T_low"] and (max_prob - p) <= GLOBAL_CONFIG["delta"]: candidates.append(f)
        
        # Giới hạn tối đa số candidates, ưu tiên prob cao nhất
        max_candidates = GLOBAL_CONFIG.get("max_candidates", 3)
        if len(candidates) > max_candidates:
            candidates = sorted(candidates, key=lambda f: festival_probs[f], reverse=True)[:max_candidates]
        
        return candidates

    # ==========================================
    # PHẦN 3: LLM INTERACTION - MULTI-TURN QUESTIONS
    # ==========================================
    
    def _get_display_name(self, technical_name):
        """
        Chuyển tên kỹ thuật (YOLO label) thành tên hiển thị tự nhiên.
        
        Args:
            technical_name: Tên kỹ thuật (VD: "binh bong dua")
            
        Returns:
            str: Tên hiển thị (VD: "bình bông dừa")
        """
        # Nếu có trong mapping, dùng tên hiển thị
        if technical_name in FEATURE_DISPLAY_NAMES:
            return FEATURE_DISPLAY_NAMES[technical_name]
        # Fallback: thay _ thành khoảng trắng
        return technical_name.replace("_", " ")
    
    def _get_technical_name(self, display_name):
        """
        Chuyển tên hiển thị ngược lại thành tên kỹ thuật.
        
        Args:
            display_name: Tên hiển thị (VD: "bình bông dừa")
            
        Returns:
            str: Tên kỹ thuật (VD: "binh bong dua") hoặc None nếu không tìm thấy
        """
        # Tìm trong mapping (reverse lookup)
        for tech_name, disp_name in FEATURE_DISPLAY_NAMES.items():
            if disp_name.lower() == display_name.lower():
                return tech_name
        # Fallback: trả về chính nó (có thể đã là tên kỹ thuật)
        return display_name
    
    def _convert_features_to_display(self, features):
        """
        Chuyển danh sách features sang tên hiển thị.
        
        Args:
            features: List tên kỹ thuật
            
        Returns:
            List tên hiển thị
        """
        return [self._get_display_name(f) for f in features]
    
    def _format_feature_list(self, features, use_display_names=True):
        """
        Format danh sách features thành chuỗi tự nhiên.
        VD: ["A", "B", "C"] → "A, B hoặc C"
        
        Args:
            features: List tên features
            use_display_names: Chuyển sang tên hiển thị (default=True)
        """
        if not features:
            return ""
        
        # Chuyển sang tên hiển thị nếu cần
        display_features = self._convert_features_to_display(features) if use_display_names else features
        
        if len(display_features) == 1:
            return display_features[0]
        if len(display_features) == 2:
            return f"{display_features[0]} hoặc {display_features[1]}"
        return ", ".join(display_features[:-1]) + f" hoặc {display_features[-1]}"
    
    def _default_questions(self, feature_groups, candidates):
        """Câu hỏi soạn sẵn, dùng khi không cần hoặc không gọi được Gemini."""
        questions = [f"Bạn có thấy {self._format_feature_list(group)} không?" for group in feature_groups]
        questions[0] = f"Hệ thống đang xem xét các lễ hội: {', '.join(candidates)}. {questions[0]}"
        return questions

    def _generate_natural_questions(self, feature_groups, candidates):
        """
        Sử dụng LLM để viết câu hỏi tự nhiên cho mọi nhóm features trong MỘT lần gọi.
        
        Args:
            feature_groups: List các nhóm features (tên kỹ thuật), mỗi nhóm là một câu hỏi
            candidates: List các lễ hội candidate
            
        Returns:
            List[str]: Các câu hỏi, theo đúng thứ tự của feature_groups
        """
        candidate_list = ", ".join(candidates)
        groups_desc = "\n".join(
            f"{number}. {', '.join(self._convert_features_to_display(group))}"
            for number, group in enumerate(feature_groups, 1)
        )
        
        prompt = f"""
Nhiệm vụ: Viết {len(feature_groups)} câu hỏi tự nhiên bằng tiếng Việt để hỏi người dùng về sự xuất hiện của các vật thể trong ảnh hoặc video.

Các lễ hội đang xem xét: {candidate_list}

Các vật thể cần hỏi trong từng câu:
{groups_desc}

Yêu cầu:
1. Câu hỏi phải tự nhiên, thân thiện như đang trò chuyện
2. Không dùng từ "đặc trưng" hay thuật ngữ kỹ thuật
3. Mỗi câu hỏi về đủ các vật thể ở dòng tương ứng và giữ nguyên tên của chúng
4. Câu hỏi ngắn gọn, dễ hiểu
5. Câu đầu tiên có thể giới thiệu ngắn về việc hệ thống đang phân tích, các câu sau không nhắc lại danh sách lễ hội
6. QUAN TRỌNG: Chỉ trả về một mảng JSON gồm đúng {len(feature_groups)} chuỗi, theo đúng thứ tự trên, không thêm gì khác

Ví dụ với 2 câu hỏi:
["Tôi thấy có vẻ liên quan đến {candidate_list}. Bạn có nhìn thấy ... ở xung quanh không?", "Bạn có để ý thấy ... không?"]
"""
        
        try:
            questions = self._ask_llm(prompt)
            if (not isinstance(questions, list) or len(questions) != len(feature_groups)
                    or not all(isinstance(question, str) and question.strip() for question in questions)):
                raise ValueError(f"Câu hỏi không đúng mẫu: {questions!r}")
            return questions
        except Exception as e:
            logger.warning(f"LLM question generation failed: {e!r}")
            return self._default_questions(feature_groups, candidates)
    
    def generate_multi_turn_questions(self, candidates, festival_unsatisfied, max_questions=3, max_features_per_question=3, use_llm=True):
        """
        Tạo tối đa 3 câu hỏi, mỗi câu hỏi tối đa 3 features.
        Ưu tiên features xuất hiện trong nhiều festival để loại nhanh.
        
        Chiến lược:
        - Đếm số festival liên quan đến mỗi feature
        - Sắp xếp theo số festival giảm dần (nhiều → hỏi trước)
        - Chia thành nhóm, mỗi nhóm tối đa 3 features
        - Dùng LLM sinh câu hỏi tự nhiên (nếu use_llm=True)
        
        Args:
            candidates: List các festival candidate
            festival_unsatisfied: Dict {festival: [rules...]} các ràng buộc chưa thỏa mãn
            max_questions: Số câu hỏi tối đa (default=3)
            max_features_per_question: Số features tối đa mỗi câu hỏi (default=3)
            use_llm: Sử dụng LLM để sinh câu hỏi tự nhiên (default=True)
            
        Returns:
            List[dict]: Danh sách câu hỏi với metadata
        """
        # Bước 1: Thu thập tất cả features và đếm số festival liên quan
        feature_to_festivals = {}  # {feature: set(festivals)}
        feature_weights = {}  # {feature: max_weight}
        
        for fest in candidates:
            rules = festival_unsatisfied.get(fest, [])
            for rule in rules:
                params = rule[1]  # List các features trong rule
                weight = rule[3]
                for feature in params:
                    if feature not in feature_to_festivals:
                        feature_to_festivals[feature] = set()
                        feature_weights[feature] = 0
                    feature_to_festivals[feature].add(fest)
                    feature_weights[feature] = max(feature_weights[feature], weight)
        
        if not feature_to_festivals:
            return []
        
        # Bước 2: Sắp xếp features theo số festival (giảm dần), sau đó theo weight (giảm dần)
        sorted_features = sorted(
            feature_to_festivals.keys(),
            key=lambda f: (len(feature_to_festivals[f]), feature_weights[f]),
            reverse=True
        )
        
        # Bước 3: Chia features thành các nhóm (mỗi nhóm tối đa max_features_per_question)
        feature_groups = []
        for i in range(0, len(sorted_features), max_features_per_question):
            group = sorted_features[i:i + max_features_per_question]
            if group:
                feature_groups.append(group)
            if len(feature_groups) >= max_questions:
                break
        
        # Bước 4: Tạo câu hỏi cho mỗi nhóm
        questions = []
        if use_llm:
            question_texts = self._generate_natural_questions(feature_groups, candidates)
        else:
            question_texts = self._default_questions(feature_groups, candidates)
        
        for idx, group in enumerate(feature_groups):
            # Xác định priority dựa trên vị trí
            if idx == 0:
                priority = "high"
                priority_desc = "phân biệt nhanh"
            elif idx == 1:
                priority = "medium"
                priority_desc = "xác nhận chi tiết"
            else:
                priority = "low"
                priority_desc = "làm rõ cuối"
            
            # Tính số festival liên quan đến nhóm này
            related_festivals = set()
            for feature in group:
                related_festivals.update(feature_to_festivals[feature])
            
            questions.append({
                "question_id": idx + 1,
                "question_text": question_texts[idx],
                "target_features": group,
                "priority": priority,
                "priority_desc": priority_desc,
                "related_festivals": list(related_festivals),
                "feature_details": {
                    f: {
                        "festivals": list(feature_to_festivals[f]),
                        "weight": feature_weights[f]
                    } for f in group
                }
            })
        
        return questions
    
    def get_question_by_turn(self, questions, turn):
        """
        Lấy câu hỏi theo lượt (turn).
        
        Args:
            questions: List câu hỏi từ generate_multi_turn_questions()
            turn: Lượt hiện tại (1, 2, 3)
            
        Returns:
            dict hoặc None nếu hết câu hỏi
        """
        if turn <= 0 or turn > len(questions):
            return None
        return questions[turn - 1]
    
    def should_continue_asking(self, festival_logits, threshold=None):
        """
        Kiểm tra có cần hỏi thêm không dựa trên confidence gap.
        
        Returns:
            bool: True nếu cần hỏi thêm, False nếu đủ tự tin
        """
        if threshold is None:
            threshold = GLOBAL_CONFIG["T_high"]
            
        probs = {f: sigmoid(l) for f, l in festival_logits.items()}
        sorted_probs = sorted(probs.values(), reverse=True)
        
        # Nếu top 1 đã đủ cao
        if sorted_probs[0] >= threshold:
            return False
        
        # Nếu khoảng cách top 1 và top 2 đủ lớn
        if len(sorted_probs) >= 2:
            gap = sorted_probs[0] - sorted_probs[1]
            if gap >= GLOBAL_CONFIG["delta"] * 2:
                return False
        
        return True
    
    def generate_consolidated_question(self, candidates, festival_unsatisfied):
        """
        Tạo 1 câu hỏi duy nhất tổng hợp tất cả các đặc trưng còn thiếu.
        (Giữ lại để backward compatible)
        """
        all_missing_features = set()
        for fest in candidates:
            rules = festival_unsatisfied[fest]
            for rule in rules:
                # Rule[1] là params (list các subclass cần tìm)
                all_missing_features.update(rule[1])
        
        if not all_missing_features:
            return None
        
        feature_list_str = ", ".join(all_missing_features)
        candidate_str = ", ".join(candidates)
        
        question = (
            f"Hệ thống đang phân vân giữa các lễ hội: {candidate_str}. "
            f"Bạn hãy quan sát kỹ video và cho biết bạn có thấy các đặc trưng sau không: "
            f"{feature_list_str}?"
        )
        
        # Trả về cả text câu hỏi và list features để dùng cho bước analyze sau này
        return {
            "question_text": question,
            "target_features": list(all_missing_features)
        }

    def _read_button_answer(self, user_answer, target_features):
        """
        Đọc những câu giao diện soạn từ các nút bấm: "Có đèn nước. Không có ghe ngo."
        Các câu này luôn theo một mẫu nên không cần LLM.

        Returns:
            Tuple (kết quả theo tên kỹ thuật, phần chữ người dùng tự gõ)
        """
        known = {"tôi không rõ.": None}
        for feature in target_features:
            name = self._get_display_name(feature).casefold()
            known[f"có {name}."] = (feature, {"status": True, "confidence": UNCERTAINTY_RULES["có"]})
            known[f"không có {name}."] = (feature, {"status": False, "confidence": UNCERTAINTY_RULES["không"]})

        result, free_text = {}, []
        for sentence in re.split(r"(?<=\.)\s+", user_answer.strip()):
            if sentence.casefold() not in known:
                free_text.append(sentence)
            elif known[sentence.casefold()]:
                feature, reading = known[sentence.casefold()]
                result[feature] = reading
        return result, " ".join(free_text)

    def analyze_complex_answer(self, question, user_answer, target_features):
        """
        Phân tích câu trả lời và map với UNCERTAINTY_RULES. Chỉ gọi LLM khi người dùng tự gõ thêm chữ.
        Trả về JSON mapping: {feature: {"status": True/False, "confidence": float}}
        
        Args:
            question: Câu hỏi đã hỏi
            user_answer: Câu trả lời của user
            target_features: List tên kỹ thuật của features
            
        Returns:
            Dict với key là tên KỸ THUẬT (để cập nhật logits)
        """
        button_result, free_text = self._read_button_answer(user_answer, target_features)
        if not free_text:
            return button_result

        # Chuyển sang tên hiển thị cho LLM hiểu
        display_features = self._convert_features_to_display(target_features)
        
        # Tạo mapping để convert ngược lại
        display_to_technical = {
            self._get_display_name(tech): tech 
            for tech in target_features
        }
        
        # Chuyển rules thành string để đưa vào prompt
        rules_desc = json.dumps(UNCERTAINTY_RULES, ensure_ascii=False)
        features_desc = ", ".join(display_features)
        
        prompt = f"""
        Nhiệm vụ: Phân tích câu trả lời của người dùng về sự xuất hiện của các vật thể ở xung quanh người dùng.
        
        Danh sách vật thể cần tìm (Features): {features_desc}
        
        Bảng điểm tin cậy (Uncertainty Rules):
        {rules_desc}
        
        Câu hỏi của hệ thống: "{question}"
        Câu trả lời của người dùng: "{user_answer}"
        
        Yêu cầu Output:
        Trả về một JSON object duy nhất. Key là tên vật thể (CHÍNH XÁC như trong danh sách Features), Value là object chứa:
        - "status": true (nếu người dùng bảo có), false (nếu người dùng bảo không).
        - "confidence": Điểm số lấy chính xác từ Bảng điểm tin cậy dựa trên từ ngữ người dùng dùng.
        
        Ví dụ: Nếu danh sách là "đèn hoa đăng, ghe ngo" và user nói "Có đèn hoa đăng nhưng chắc không có ghe ngo", output:
        {{
            "đèn hoa đăng": {{"status": true, "confidence": 1.0}},
            "ghe ngo": {{"status": false, "confidence": 0.35}}
        }}
        
        QUAN TRỌNG: Key trong JSON phải CHÍNH XÁC như tên trong danh sách Features.
        Bỏ qua những vật thể mà người dùng không nhắc tới.
        Chỉ trả về JSON, không thêm markdown.
        """
        
        try:
            parsed_result = self._ask_llm(prompt)
            
            # Convert display names về technical names
            technical_result = {}
            for display_name, value in parsed_result.items():
                # Tìm technical name tương ứng
                tech_name = display_to_technical.get(display_name)
                if tech_name:
                    technical_result[tech_name] = value
                else:
                    # Fallback: thử tìm trực tiếp hoặc dùng reverse lookup
                    tech_name = self._get_technical_name(display_name)
                    technical_result[tech_name] = value
            
            # Nút bấm là câu trả lời rõ ràng nhất nên được ưu tiên hơn cách hiểu của LLM
            return {**technical_result, **button_result}
        except Exception as e:
            logger.warning(f"LLM answer analysis failed: {e!r}")
            if not button_result:
                raise  # Báo lỗi để người dùng gửi lại, thay vì lặng lẽ bỏ qua câu trả lời
            return button_result

    def update_logits_from_consolidated_answer(self, festival_logits, candidates, festival_unsatisfied, parsed_answer):
        """
        Cập nhật điểm Logit dựa trên kết quả phân tích JSON.
        (Có thưởng có phạt).
        """
        final_logits = festival_logits.copy()
        parsed_answer = {normalize_label(label): value for label, value in parsed_answer.items()}
        
        #print("\nCập nhật điểm dựa trên câu trả lời...")
        
        for fest in candidates:
            unsatisfied_rules = festival_unsatisfied[fest]
            
            for rule in unsatisfied_rules:
                params = rule[1]
                weight = rule[3]
                
                # Kiểm tra xem feature trong rule này có được user nhắc tới không
                # Một rule có thể yêu cầu nhiều params (VD: ["A", "B"]). 
                # Đơn giản hóa: Nếu bất kỳ param nào trong rule được nhắc tới
                
                for param in params:
                    param = normalize_label(param)
                    if param in parsed_answer:
                        data = parsed_answer[param]
                        status = data.get("status")
                        conf = data.get("confidence", 0.5)
                        
                        if status is True:
                            # User xác nhận CÓ -> Cộng điểm
                            # Delta = Weight * Confidence
                            delta = weight * conf
                            final_logits[fest] += delta
                            #print(f"   => [{fest}] '{param}' CÓ (conf={conf}): +{delta:.2f}")
                            
                        elif status is False:
                            # User xác nhận KHÔNG -> Trừ điểm (Phương án A)
                            # Penalty = (Weight * Confidence) / 2
                            penalty = (weight * conf) / 2
                            final_logits[fest] -= penalty
                            #print(f"   => [{fest}] '{param}' KHÔNG (conf={conf}): -{penalty:.2f}")
                            
        return final_logits


    def decide_final_result(self, final_logits):
        """Kết luận cuối cùng"""
        final_probs = {f: sigmoid(l) for f, l in final_logits.items()}
        results = []

        sorted_res = sorted(final_probs.items(), key=lambda x: x[1], reverse=True)
        for f, p in sorted_res:
            if p >= GLOBAL_CONFIG["T_out"]:
                results.append(f)

        if results:
            logger.info(f"Final result: {results}")
        else:
            logger.info("No festival passed threshold")

        return results, final_probs


if __name__ == "__main__":
    # Test
    model = YOLOCSVPipeline(model_path='./weight/best_openvino_model/', csv_path="./uploads/artifacts/merged_data.csv")
    logger.info(model.process_video("/Users/thien/Downloads/Zalo/nghinh ong 2.mp4", confidence_threshold=0.5))
