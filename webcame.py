import cv2
import os
import numpy as np
import pickle
import pandas as pd
from insightface.app import FaceAnalysis
from datetime import datetime
import json

class VideoFaceRecognizer:
    def __init__(self, model_path='dataset/face_classifier.pkl'):
        """
        Initialize the Video Face Recognizer for Phase 2
        """
        # Load trained classifier and label encoder
        try:
            with open(model_path, 'rb') as f:
                self.model, self.le = pickle.load(f)
            print("✅ Model loaded successfully")
        except FileNotFoundError:
            print(f"❌ Error: Model file '{model_path}' not found!")
            print("Please ensure you have completed Phase 1 training first.")
            raise
        
        # Initialize InsightFace
        self.app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print("✅ Face detection model initialized")
    
    def process_video_with_annotation(self, input_video_path, output_video_path=None, 
                                    confidence_threshold=0.5, show_preview=False):
        """
        Process input video and return annotated video with student face detection
        
        Args:
            input_video_path (str): Path to input video file
            output_video_path (str): Path to save annotated output video
            confidence_threshold (float): Minimum confidence for student recognition
            show_preview (bool): Whether to show real-time preview window
        
        Returns:
            tuple: (recognized_students_set, unknown_detected_bool, output_video_path)
        """
        
        # Check if input video exists
        if not os.path.exists(input_video_path):
            raise FileNotFoundError(f"Input video file '{input_video_path}' not found!")
        
        # Setup output video path
        if output_video_path is None:
            base_name = os.path.splitext(os.path.basename(input_video_path))[0]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_video_path = f"annotated_{base_name}_{timestamp}.mp4"
        
        # Open input video
        cap = cv2.VideoCapture(input_video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Input Video: {input_video_path}")
        print(f"📊 Video Info: {width}x{height} @ {fps}FPS, {total_frames} frames")
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        # Initialize tracking variables
        recognized_students = set()
        unknown_present = False
        frame_count = 0
        processed_frames = 0
        
        print(f"🎬 Processing video...")
        print("="*60)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every frame (you can skip frames for faster processing if needed)
            # if frame_count % 2 != 0:  # Process every 2nd frame for speed
            #     writer.write(frame)
            #     continue
            
            processed_frames += 1
            
            # Create a copy for annotation
            annotated_frame = frame.copy()
            
            # Detect faces in the frame
            faces = self.app.get(frame)
            
            # Process each detected face
            for face_idx, face in enumerate(faces):
                # Get face bounding box
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox
                
                # Get face embedding
                embedding = face.embedding
                if embedding is None:
                    continue
                
                # Predict student identity using trained classifier
                embedding = embedding.reshape(1, -1)
                prediction = self.model.predict(embedding)
                confidence_scores = self.model.predict_proba(embedding)
                max_confidence = np.max(confidence_scores)
                
                # Determine if face is recognized or unknown
                if max_confidence >= confidence_threshold:
                    # Recognized student
                    predicted_label = self.le.inverse_transform(prediction)[0]
                    recognized_students.add(predicted_label)
                    
                    # Green box for recognized students
                    box_color = (0, 255, 0)
                    label_text = f"ID: {predicted_label}"
                    confidence_text = f"Conf: {max_confidence:.2f}"
                    
                else:
                    # Unknown person
                    unknown_present = True
                    
                    # Red box for unknown persons
                    box_color = (0, 0, 255)
                    label_text = "Unknown"
                    confidence_text = f"Conf: {max_confidence:.2f}"
                
                # Draw bounding box around face
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 3)
                
                # Prepare label background
                label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                conf_size = cv2.getTextSize(confidence_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                
                # Draw label background rectangles
                cv2.rectangle(annotated_frame, 
                            (x1, y1 - label_size[1] - conf_size[1] - 20), 
                            (x1 + max(label_size[0], conf_size[0]) + 10, y1), 
                            box_color, -1)
                
                # Draw label texts
                cv2.putText(annotated_frame, label_text, 
                          (x1 + 5, y1 - conf_size[1] - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.putText(annotated_frame, confidence_text, 
                          (x1 + 5, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add frame information overlay
            info_text = f"Frame: {frame_count}/{total_frames} | Faces: {len(faces)} | Students: {len(recognized_students)}"
            cv2.rectangle(annotated_frame, (10, 10), (750, 45), (0, 0, 0), -1)
            cv2.putText(annotated_frame, info_text, (15, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Add recognized students list (if any)
            if recognized_students:
                students_text = f"Present: {', '.join(sorted(list(recognized_students)))}"
                if len(students_text) > 80:  # Truncate if too long
                    students_text = students_text[:77] + "..."
                
                cv2.rectangle(annotated_frame, (10, 50), (min(len(students_text) * 8 + 20, width-10), 75), (0, 100, 0), -1)
                cv2.putText(annotated_frame, students_text, (15, 65), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Write annotated frame to output video
            writer.write(annotated_frame)
            
            # Show preview window if requested
            if show_preview:
                # Resize for display if too large
                display_frame = annotated_frame
                if width > 1280:
                    scale = 1280 / width
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    display_frame = cv2.resize(annotated_frame, (new_width, new_height))
                
                cv2.imshow('Face Recognition - Press Q to quit', display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("⚠️ Processing interrupted by user")
                    break
            
            # Progress indicator
            if frame_count % (total_frames // 20) == 0:  # Show progress every 5%
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
        
        # Cleanup
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        
        # Generate summary report
        self._generate_summary_report(input_video_path, output_video_path, 
                                    recognized_students, unknown_present, 
                                    processed_frames, total_frames)
        
        return recognized_students, unknown_present, output_video_path
    
    def _generate_summary_report(self, input_path, output_path, recognized_students, 
                               unknown_present, processed_frames, total_frames):
        """Generate and display processing summary"""
        
        print("\n" + "="*60)
        print("🎓 FACE RECOGNITION PROCESSING COMPLETE")
        print("="*60)
        print(f"📹 Input Video: {input_path}")
        print(f"💾 Output Video: {output_path}")
        print(f"⚡ Processed: {processed_frames}/{total_frames} frames")
        print(f"👥 Students Detected: {len(recognized_students)}")
        
        if recognized_students:
            print(f"📋 Student List: {', '.join(sorted(list(recognized_students)))}")
        else:
            print("📋 No students recognized in video")
        
        if unknown_present:
            print("⚠️  Unknown individuals detected in video")
        else:
            print("✅ No unknown individuals detected")
        
        # Save report to JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'input_video': input_path,
            'output_video': output_path,
            'total_frames': total_frames,
            'processed_frames': processed_frames,
            'students_detected': sorted(list(recognized_students)),
            'total_students': len(recognized_students),
            'unknown_detected': unknown_present
        }
        
        report_file = f"attendance_report_{timestamp}.json"
        with open(report_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"📊 Report saved: {report_file}")
        print("="*60)

    def process_webcam_realtime(self, confidence_threshold=0.65, save_recording=False):
        """
        Real-time webcam processing with live annotation and optional recording
        
        Args:
            confidence_threshold (float): Minimum confidence for student recognition
            save_recording (bool): Whether to save the webcam session as video
        
        Returns:
            tuple: (recognized_students_set, unknown_detected_bool)
        """
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)  # 0 for default webcam
        
        if not cap.isOpened():
            raise RuntimeError("❌ Cannot access webcam! Please check camera permissions.")
        
        # Get webcam properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30  # Default to 30 if unknown
        
        print(f"📹 Webcam initialized: {width}x{height} @ {fps}FPS")
        
        # Setup video writer if recording is enabled
        writer = None
        if save_recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            recording_path = f"webcam_attendance_{timestamp}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(recording_path, fourcc, fps, (width, height))
            print(f"🔴 Recording enabled: {recording_path}")
        
        # Initialize tracking variables
        recognized_students = set()
        unknown_present = False
        frame_count = 0
        
        print("\n🎥 Starting Real-time Face Recognition")
        print("="*50)
        print("📋 Controls:")
        print("   'q' - Quit")
        print("   'r' - Reset attendance list")
        print("   's' - Save current attendance report")
        print("   'space' - Pause/Resume")
        print("="*50)
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from webcam")
                    break
                
                frame_count += 1
            
            # Create a copy for annotation
            annotated_frame = frame.copy()
            
            if not paused:
                # Detect faces in the frame
                faces = self.app.get(frame)
                
                # Process each detected face
                for face_idx, face in enumerate(faces):
                    # Get face bounding box
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = bbox
                    
                    # Get face embedding
                    embedding = face.embedding
                    if embedding is None:
                        continue
                    
                    # Predict student identity
                    embedding = embedding.reshape(1, -1)
                    prediction = self.model.predict(embedding)
                    confidence_scores = self.model.predict_proba(embedding)
                    max_confidence = np.max(confidence_scores)
                    
                    # Determine if face is recognized or unknown
                    if max_confidence >= confidence_threshold:
                        # Recognized student
                        predicted_label = self.le.inverse_transform(prediction)[0]
                        recognized_students.add(predicted_label)
                        
                        # Green box for recognized students
                        box_color = (0, 255, 0)
                        label_text = f"ID: {predicted_label}"
                        confidence_text = f"{max_confidence:.2f}"
                        
                    else:
                        # Unknown person
                        unknown_present = True
                        
                        # Red box for unknown persons
                        box_color = (0, 0, 255)
                        label_text = "Unknown"
                        confidence_text = f"{max_confidence:.2f}"
                    
                    # Draw bounding box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 3)
                    
                    # Draw label background
                    label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    conf_size = cv2.getTextSize(confidence_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    
                    cv2.rectangle(annotated_frame, 
                                (x1, y1 - label_size[1] - conf_size[1] - 15), 
                                (x1 + max(label_size[0], conf_size[0]) + 10, y1), 
                                box_color, -1)
                    
                    # Draw texts
                    cv2.putText(annotated_frame, label_text, 
                              (x1 + 5, y1 - conf_size[1] - 8), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.putText(annotated_frame, confidence_text, 
                              (x1 + 5, y1 - 3), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add status overlays
            status_color = (0, 100, 0) if not paused else (0, 0, 100)
            status_text = "LIVE" if not paused else "PAUSED"
            
            # Top status bar
            cv2.rectangle(annotated_frame, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.putText(annotated_frame, f"Webcam Attendance - {status_text}", 
                      (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Current info
            info_text = f"Present: {len(recognized_students)} | Frame: {frame_count}"
            cv2.putText(annotated_frame, info_text, 
                      (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Recording indicator
            if save_recording and writer:
                cv2.circle(annotated_frame, (width - 30, 30), 10, (0, 0, 255), -1)
                cv2.putText(annotated_frame, "REC", 
                          (width - 55, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Student list overlay (bottom)
            if recognized_students:
                students_list = sorted(list(recognized_students))
                y_pos = height - 60
                
                # Background for student list
                cv2.rectangle(annotated_frame, (0, height - 80), (width, height), (0, 100, 0), -1)
                cv2.putText(annotated_frame, f"Students Present ({len(students_list)}):", 
                          (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Student names
                students_text = ", ".join(students_list)
                if len(students_text) > 80:
                    students_text = students_text[:77] + "..."
                
                cv2.putText(annotated_frame, students_text, 
                          (10, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Control instructions
            cv2.putText(annotated_frame, "Controls: Q-Quit | R-Reset | S-Save | Space-Pause", 
                      (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Save frame if recording
            if writer and not paused:
                writer.write(annotated_frame)
            
            # Display the frame
            cv2.imshow('Real-time Face Recognition - Webcam', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n🛑 Exiting webcam mode...")
                break
            elif key == ord('r'):
                recognized_students.clear()
                unknown_present = False
                print("🔄 Attendance list reset")
            elif key == ord('s'):
                self._save_realtime_report(recognized_students, unknown_present)
            elif key == ord(' '):  # Spacebar
                paused = not paused
                print(f"⏸️ {'Paused' if paused else 'Resumed'}")
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Final report
        self._generate_webcam_summary(recognized_students, unknown_present, frame_count, save_recording)
        
        return recognized_students, unknown_present
    
    def _save_realtime_report(self, recognized_students, unknown_present):
        """Save current attendance status to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'mode': 'webcam_realtime',
            'students_present': sorted(list(recognized_students)),
            'total_present': len(recognized_students),
            'unknown_detected': unknown_present
        }
        
        report_file = f"realtime_attendance_{timestamp}.json"
        with open(report_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"💾 Report saved: {report_file}")
    
    def _generate_webcam_summary(self, recognized_students, unknown_present, frame_count, was_recording):
        """Generate webcam session summary"""
        print("\n" + "="*50)
        print("📷 WEBCAM SESSION COMPLETE")
        print("="*50)
        print(f"⏱️  Total frames processed: {frame_count}")
        print(f"👥 Students detected: {len(recognized_students)}")
        
        if recognized_students:
            print(f"📋 Student list: {', '.join(sorted(list(recognized_students)))}")
        else:
            print("📋 No students were recognized")
        
        if unknown_present:
            print("⚠️  Unknown individuals detected")
        else:
            print("✅ No unknown individuals")
        
        if was_recording:
            print("🎥 Session was recorded")
        
        # Auto-save final report
        self._save_realtime_report(recognized_students, unknown_present)
        print("="*50)

def main():
    """
    Main function - Choose between video file or webcam processing
    """
    
    import sys
    
    # Configuration
    MODEL_PATH = 'dataset/face_classifier.pkl'
    CONFIDENCE_THRESHOLD = 0.65
    
    print("🚀 Face Recognition Attendance System - Phase 2")
    print("="*50)
    print("Choose mode:")
    print("1. Process video file")
    print("2. Real-time webcam")
    print("="*50)
    
    try:
        # Get user choice
        if len(sys.argv) > 1:
            choice = sys.argv[1]
        else:
            choice = input("Enter choice (1 or 2): ").strip()
        
        # Initialize the recognizer
        print("\n🔧 Initializing Face Recognition System...")
        recognizer = VideoFaceRecognizer(model_path=MODEL_PATH)
        
        if choice == '1':
            # Video file processing
            INPUT_VIDEO = input("Enter video file path (or press Enter for 'Videos/sample_1.mp4'): ").strip()
            if not INPUT_VIDEO:
                INPUT_VIDEO = 'Videos/sample_1.mp4'
            
            OUTPUT_VIDEO = input("Enter output video path (or press Enter for auto): ").strip()
            if not OUTPUT_VIDEO:
                OUTPUT_VIDEO = None
            
            print(f"\n📹 Processing video: {INPUT_VIDEO}")
            
            recognized_students, unknown_detected, output_path = recognizer.process_video_with_annotation(
                input_video_path=INPUT_VIDEO,
                output_video_path=OUTPUT_VIDEO,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                show_preview=True
            )
            
            print(f"\n✅ SUCCESS! Annotated video saved to: {output_path}")
            
        elif choice == '2':
            # Webcam processing
            save_recording = input("Save webcam session as video? (y/N): ").strip().lower() == 'y'
            
            print(f"\n📷 Starting webcam mode...")
            if save_recording:
                print("🔴 Recording enabled")
            
            recognized_students, unknown_detected = recognizer.process_webcam_realtime(
                confidence_threshold=CONFIDENCE_THRESHOLD,
                save_recording=save_recording
            )
            
        else:
            print("❌ Invalid choice. Please run again.")
            return
        
        # Final summary
        if recognized_students:
            print(f"\n🎓 Final Result: {len(recognized_students)} students detected")
            print(f"📋 Students: {', '.join(sorted(list(recognized_students)))}")
        else:
            print("\n❌ No students were recognized")
            
    except FileNotFoundError as e:
        print(f"❌ File Error: {e}")
        print("💡 Please check your file paths and ensure the model exists")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Please check your setup and try again")

if __name__ == "__main__":
    main()