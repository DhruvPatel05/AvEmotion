"""
Inference Script
----------------
Run emotion detection on:
- Single image
- Batch of images
- Webcam (real-time)
- Video file
"""

import os
import sys
import argparse
import numpy as np
import cv2
import tensorflow as tf
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class EmotionDetector:
    """Emotion detection inference class."""

    def __init__(self, model_path, emotion_labels=None):
        """
        Initialize emotion detector.

        Args:
            model_path: Path to trained model (.h5 file)
            emotion_labels: List of emotion names (auto-detected if None)
        """

        print(f"Loading model from: {model_path}")
        self.model = tf.keras.models.load_model(model_path)

        # Get input shape from model
        input_shape = self.model.input_shape
        self.img_size = (input_shape[1], input_shape[2])
        self.channels = input_shape[3]
        self.color_mode = cv2.COLOR_BGR2RGB if self.channels == 3 else cv2.COLOR_BGR2GRAY

        # Emotion labels
        if emotion_labels is None:
            self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        else:
            self.emotion_labels = emotion_labels

        self.num_classes = len(self.emotion_labels)

        print(f"Model expects: {self.img_size} images with {self.channels} channel(s)")
        print(f"Emotions: {self.emotion_labels}")

        # Face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def preprocess_face(self, face_img):
        """
        Preprocess face image for model.

        Args:
            face_img: Face image (BGR or grayscale)

        Returns:
            Preprocessed image ready for model
        """

        # Resize
        face = cv2.resize(face_img, self.img_size)

        # Convert color if needed
        if self.channels == 1 and len(face.shape) == 3:
            face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        elif self.channels == 3 and len(face.shape) == 2:
            face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)

        # Normalize
        face = face.astype('float32') / 255.0

        # Reshape for model
        if self.channels == 1:
            face = np.expand_dims(face, axis=-1)  # Add channel dimension

        face = np.expand_dims(face, axis=0)  # Add batch dimension

        return face

    def predict_emotion(self, face_img):
        """
        Predict emotion from face image.

        Args:
            face_img: Face image

        Returns:
            (emotion_label, confidence, all_probabilities)
        """

        # Preprocess
        processed = self.preprocess_face(face_img)

        # Predict
        predictions = self.model.predict(processed, verbose=0)[0]

        # Get top prediction
        emotion_idx = np.argmax(predictions)
        emotion = self.emotion_labels[emotion_idx]
        confidence = predictions[emotion_idx]

        return emotion, confidence, predictions

    def predict_image(self, image_path, detect_face=True):
        """
        Predict emotion from image file.

        Args:
            image_path: Path to image
            detect_face: Whether to detect face first

        Returns:
            (emotion, confidence, probabilities) or None if no face detected
        """

        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not load image {image_path}")
            return None

        if detect_face:
            # Detect face
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            if len(faces) == 0:
                print("No face detected in image")
                return None

            # Use first detected face
            (x, y, w, h) = faces[0]
            face = img[y:y+h, x:x+w]
        else:
            face = img

        # Predict
        emotion, confidence, probabilities = self.predict_emotion(face)

        return emotion, confidence, probabilities

    def predict_webcam(self, camera_index=0, display=True):
        """
        Real-time emotion detection from webcam.

        Args:
            camera_index: Camera device index (0 for default)
            display: Whether to display video window

        Press 'q' to quit.
        """

        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            print("Error: Could not open camera")
            return

        print("\nWebcam emotion detection started!")
        print("Press 'q' to quit\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            # Process each face
            for (x, y, w, h) in faces:
                # Extract face
                face = frame[y:y+h, x:x+w]

                # Predict emotion
                emotion, confidence, probabilities = self.predict_emotion(face)

                # Draw rectangle
                color = (0, 255, 0) if confidence > 0.6 else (0, 255, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                # Draw label
                label = f"{emotion}: {confidence:.2%}"
                cv2.putText(
                    frame,
                    label,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2
                )

                # Draw emotion probabilities bar
                bar_y = y + h + 20
                bar_height = 15
                bar_width = w

                for i, (emo, prob) in enumerate(zip(self.emotion_labels, probabilities)):
                    # Draw bar
                    filled_width = int(bar_width * prob)
                    cv2.rectangle(
                        frame,
                        (x, bar_y + i * bar_height),
                        (x + filled_width, bar_y + i * bar_height + bar_height - 2),
                        (255, 100, 0),
                        -1
                    )

                    # Draw label
                    cv2.putText(
                        frame,
                        f"{emo}: {prob:.2%}",
                        (x + bar_width + 10, bar_y + i * bar_height + 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1
                    )

            # Display
            if display:
                cv2.imshow('Emotion Detection', frame)

            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def predict_video(self, video_path, output_path=None, display=True):
        """
        Emotion detection on video file.

        Args:
            video_path: Path to input video
            output_path: Path to save output video (None = don't save)
            display: Whether to display video
        """

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")

        # Video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Detect faces and emotions (same as webcam)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                emotion, confidence, _ = self.predict_emotion(face)

                color = (0, 255, 0) if confidence > 0.6 else (0, 255, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                label = f"{emotion}: {confidence:.2%}"
                cv2.putText(frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # Write frame
            if writer:
                writer.write(frame)

            # Display
            if display:
                cv2.imshow('Video Emotion Detection', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Progress
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"\nProcessed {frame_count} frames")
        if output_path:
            print(f"Saved to: {output_path}")


def main():
    """Command-line interface."""

    parser = argparse.ArgumentParser(description='Emotion detection inference')

    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model (.h5 file)')

    parser.add_argument('--mode', type=str, default='webcam',
                        choices=['image', 'webcam', 'video'],
                        help='Inference mode')

    parser.add_argument('--input', type=str, default=None,
                        help='Input file (for image/video modes)')

    parser.add_argument('--output', type=str, default=None,
                        help='Output file (for video mode)')

    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index (for webcam mode)')

    parser.add_argument('--no-display', action='store_true',
                        help='Disable video display')

    args = parser.parse_args()

    # Create detector
    detector = EmotionDetector(args.model)

    # Run inference
    if args.mode == 'image':
        if not args.input:
            print("Error: --input required for image mode")
            return

        result = detector.predict_image(args.input)
        if result:
            emotion, confidence, probabilities = result
            print(f"\nPredicted emotion: {emotion}")
            print(f"Confidence: {confidence:.2%}")
            print("\nAll probabilities:")
            for emo, prob in zip(detector.emotion_labels, probabilities):
                print(f"  {emo:12s}: {prob:.2%}")

    elif args.mode == 'webcam':
        detector.predict_webcam(
            camera_index=args.camera,
            display=not args.no_display
        )

    elif args.mode == 'video':
        if not args.input:
            print("Error: --input required for video mode")
            return

        detector.predict_video(
            video_path=args.input,
            output_path=args.output,
            display=not args.no_display
        )


if __name__ == "__main__":
    main()
