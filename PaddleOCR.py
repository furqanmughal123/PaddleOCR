import sys
import os

# Suppress the model source check to speed up startup
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

from PyQt6.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout, 
                             QWidget, QPushButton, QFileDialog, QTextEdit, 
                             QHBoxLayout, QFrame, QProgressBar, QMessageBox, QComboBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtPrintSupport import QPrinter

class OCRInitWorker(QThread):
    finished = pyqtSignal(object)
    
    def __init__(self, lang='ar'):
        super().__init__()
        self.lang = lang

    def run(self):
        # Initializing PaddleOCR in a background thread to keep UI responsive
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(use_textline_orientation=True, lang=self.lang, enable_mkldnn=False)
        self.finished.emit(ocr)

class OCRWorker(QThread):
    finished = pyqtSignal(list, str)
    error = pyqtSignal(str)
    progress_update = pyqtSignal(int)

    def __init__(self, ocr, file_path):
        super().__init__()
        self.ocr = ocr
        self.file_path = file_path

    def process_result_item(self, result, output_lines, confidences):
        if result:
            for item in result:
                if item is None: continue
                try:
                    texts = item['rec_texts']
                    scores = item['rec_scores']
                    
                    # Try to get bounding boxes to detect paragraphs via line spacing
                    polys = None
                    if 'dt_polys' in item and len(item['dt_polys']) == len(texts):
                        polys = item['dt_polys']
                    elif 'rec_polys' in item and len(item['rec_polys']) == len(texts):
                        polys = item['rec_polys']
                    elif 'rec_boxes' in item and len(item['rec_boxes']) == len(texts):
                        polys = item['rec_boxes']
                        
                    # Filter out low-confidence detections and noise
                    valid_items = []
                    for idx, (text, score) in enumerate(zip(texts, scores)):
                        text = text.strip()
                        # Discard very low confidence, empty text, or 1-char noise
                        if score > 0.40 and len(text) > 0:
                            if len(text) == 1 and score < 0.50:
                                continue
                            valid_items.append({
                                'text': text,
                                'score': score,
                                'poly': polys[idx] if polys is not None else None
                            })
                            
                    if not valid_items:
                        continue
                        
                    formatted_text = ""
                    for i, item in enumerate(valid_items):
                        text = item['text']
                        score = item['score']
                        poly = item['poly']
                        
                        confidences.append(score)
                        
                        if i == 0:
                            formatted_text = text
                        else:
                            is_new_paragraph = False
                            
                            # Use vertical gap between bounding boxes to detect new paragraphs
                            if poly is not None and valid_items[i-1]['poly'] is not None:
                                try:
                                    prev_poly = valid_items[i-1]['poly']
                                    curr_poly = poly
                                    
                                    # Handle standard 4-point polygon format
                                    if len(prev_poly) == 4 and len(prev_poly[0]) == 2:
                                        prev_bottom = max(prev_poly[2][1], prev_poly[3][1])
                                        prev_top = min(prev_poly[0][1], prev_poly[1][1])
                                        curr_top = min(curr_poly[0][1], curr_poly[1][1])
                                        
                                        prev_height = prev_bottom - prev_top
                                        vertical_gap = curr_top - prev_bottom
                                        
                                        # If vertical gap is more than 60% of the line height, it's a new paragraph
                                        if prev_height > 0 and vertical_gap > (prev_height * 0.6):
                                            is_new_paragraph = True
                                except:
                                    pass
                            
                            # Text heuristic fallback (in case bounding boxes fail or are missing)
                            prev_text = formatted_text.strip()
                            if poly is None or valid_items[i-1]['poly'] is None:
                                if prev_text.endswith(('.', ':', '!', '?')) and text.startswith(('Volume', 'Narrated', 'BOOK', 'Chapter')):
                                    is_new_paragraph = True
                            
                            if is_new_paragraph:
                                formatted_text += "\n\n" + text
                            elif prev_text.endswith('-'):
                                formatted_text = formatted_text[:-1] + text # merge hyphenated word
                            else:
                                formatted_text += " " + text
                                
                    if formatted_text:
                        output_lines.append(formatted_text)
                except (KeyError, TypeError):
                    output_lines.append(str(item))

    def run(self):
        try:
            output_lines = []
            confidences = []
            
            if self.file_path.lower().endswith('.pdf'):
                import fitz
                import numpy as np
                
                doc = fitz.open(self.file_path)
                total_pages = len(doc)
                
                for i in range(total_pages):
                    page = doc.load_page(i)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) # Zoom for better OCR
                    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                    
                    if pix.n == 4:
                        img = img[:, :, :3] # discard alpha
                    
                    result = self.ocr.ocr(img)
                    self.process_result_item(result, output_lines, confidences)
                    
                    percent = int(((i + 1) / total_pages) * 100)
                    self.progress_update.emit(percent)
                
                doc.close()
            else:
                self.progress_update.emit(25)
                result = self.ocr.ocr(self.file_path)
                self.progress_update.emit(75)
                self.process_result_item(result, output_lines, confidences)
                self.progress_update.emit(100)
            
            if output_lines:
                if confidences:
                    avg_conf = sum(confidences) / len(confidences)
                    output_lines.append("\n" + "-"*40)
                    output_lines.append(f"Total Average Confidence: {avg_conf:.4f}")
                self.finished.emit(output_lines, "OCR Complete!")
            else:
                self.finished.emit([], "OCR Complete! No text found.")
        except Exception as e:
            self.error.emit(str(e))

class ModernOCRApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PaddleOCR Studio")
        self.resize(850, 650)
        self.ocr = None

        # Apply Global Dark Theme (Catppuccin Macchiato inspired)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #24273a;
            }
            QLabel {
                color: #cad3f5;
            }
            QTextEdit {
                background-color: #1e2030;
                color: #a6da95;
                border: 1px solid #363a4f;
                border-radius: 8px;
                padding: 15px;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 14px;
            }
            QTextEdit:focus {
                border: 1px solid #8aadf4;
            }
            QScrollBar:vertical {
                border: none;
                background: #24273a;
                width: 10px;
                margin: 0px 0px 0px 0px;
            }
            QScrollBar::handle:vertical {
                background: #494d64;
                min-height: 20px;
                border-radius: 5px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
        """)

        # Central Widget & Layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(30, 30, 30, 30)
        self.main_layout.setSpacing(20)

        # Header Title
        self.title_label = QLabel("PaddleOCR Studio")
        self.title_label.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("color: #8aadf4; margin-bottom: 5px;")
        self.main_layout.addWidget(self.title_label)

        # Language Selector
        self.lang_layout = QHBoxLayout()
        self.lang_layout.addStretch()
        self.lang_label = QLabel("Language:")
        self.lang_label.setFont(QFont("Segoe UI", 12))
        self.lang_label.setStyleSheet("color: #cad3f5;")
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Arabic", "ar")
        self.lang_combo.addItem("Urdu", "ur")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.setStyleSheet("""
            QComboBox {
                background-color: #363a4f;
                color: #cad3f5;
                border: 1px solid #5b6078;
                border-radius: 4px;
                padding: 4px 8px;
                min-width: 100px;
                font-size: 12px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox:disabled {
                background-color: #1e2030;
                color: #5b6078;
            }
        """)
        self.lang_combo.currentIndexChanged.connect(self.change_language)
        self.lang_layout.addWidget(self.lang_label)
        self.lang_layout.addWidget(self.lang_combo)
        self.lang_layout.addStretch()
        self.main_layout.addLayout(self.lang_layout)

        # Drop Zone Frame
        self.drop_frame = QFrame()
        self.drop_frame.setObjectName("DropFrame")
        self.drop_frame.setAcceptDrops(True)
        self.drop_layout = QVBoxLayout(self.drop_frame)
        self.drop_layout.setContentsMargins(40, 40, 40, 40)
        self.drop_layout.setSpacing(15)

        self.drop_frame.setStyleSheet("""
            QFrame#DropFrame {
                background-color: #363a4f;
                border: 2px dashed #5b6078;
                border-radius: 12px;
            }
            QFrame#DropFrame:hover {
                border: 2px dashed #8aadf4;
                background-color: #3e4259;
            }
        """)
        
        # Override drop events on frame directly
        self.drop_frame.dragEnterEvent = self.dragEnterEvent
        self.drop_frame.dragLeaveEvent = self.dragLeaveEvent
        self.drop_frame.dropEvent = self.dropEvent

        self.drop_icon = QLabel("📥")
        self.drop_icon.setFont(QFont("Segoe UI", 48))
        self.drop_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_layout.addWidget(self.drop_icon)

        self.drop_text = QLabel("Drag & Drop Image or PDF Here")
        self.drop_text.setFont(QFont("Segoe UI", 16))
        self.drop_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_layout.addWidget(self.drop_text)

        self.browse_btn = QPushButton("Browse Files")
        self.browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.browse_btn.setMinimumHeight(45)
        self.browse_btn.setMinimumWidth(150)
        self.browse_btn.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self.browse_btn.setStyleSheet("""
            QPushButton {
                background-color: #8aadf4;
                color: #181926;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #b7bdf8;
            }
            QPushButton:pressed {
                background-color: #7dc4e4;
            }
            QPushButton:disabled {
                background-color: #494d64;
                color: #8087a2;
            }
        """)
        self.browse_btn.clicked.connect(self.browse_file)
        
        # Center the browse button
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(self.browse_btn)
        btn_layout.addStretch()
        self.drop_layout.addLayout(btn_layout)

        self.main_layout.addWidget(self.drop_frame)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setStyleSheet("""
            QProgressBar {
                border: none;
                background-color: #363a4f;
                border-radius: 3px;
            }
            QProgressBar::chunk {
                background-color: #a6da95;
                border-radius: 3px;
            }
        """)
        self.progress.hide()
        self.main_layout.addWidget(self.progress)

        # Results area
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("OCR results will beautifully appear here...")
        self.main_layout.addWidget(self.result_text, stretch=1)

        # Bottom Bar: Status Label + Download PDF Button
        self.bottom_layout = QHBoxLayout()
        
        self.status_label = QLabel("Initializing AI Models... Please wait.")
        self.status_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.status_label.setStyleSheet("color: #ed8796;")
        self.bottom_layout.addWidget(self.status_label, stretch=1)

        self.export_btn = QPushButton("📄 Download PDF")
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.setMinimumHeight(35)
        self.export_btn.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self.export_btn.setStyleSheet("""
            QPushButton {
                background-color: #a6da95;
                color: #181926;
                border: none;
                border-radius: 6px;
                padding: 5px 15px;
            }
            QPushButton:hover {
                background-color: #8bd5ca;
            }
            QPushButton:pressed {
                background-color: #f5a97f;
            }
            QPushButton:disabled {
                background-color: #494d64;
                color: #8087a2;
            }
        """)
        self.export_btn.setEnabled(False) # Only enable when there's text
        self.export_btn.clicked.connect(self.save_pdf)
        self.bottom_layout.addWidget(self.export_btn)

        self.main_layout.addLayout(self.bottom_layout)

        # Allow dragging on the whole window
        self.setAcceptDrops(True)

        # Start Initialization Thread (prevents UI freeze)
        self.browse_btn.setEnabled(False)
        self.lang_combo.setEnabled(False)
        self.init_worker = OCRInitWorker(self.lang_combo.currentData())
        self.init_worker.finished.connect(self.on_init_complete)
        self.init_worker.start()

    def change_language(self):
        self.ocr = None
        self.status_label.setText("Changing language model... Please wait.")
        self.status_label.setStyleSheet("color: #ed8796;")
        self.browse_btn.setEnabled(False)
        self.lang_combo.setEnabled(False)
        
        self.init_worker = OCRInitWorker(self.lang_combo.currentData())
        self.init_worker.finished.connect(self.on_init_complete)
        self.init_worker.start()

    def on_init_complete(self, ocr_instance):
        self.ocr = ocr_instance
        self.status_label.setText("Ready. Drop an image or PDF to start OCR.")
        self.status_label.setStyleSheet("color: #a6da95;")
        self.browse_btn.setEnabled(True)
        self.lang_combo.setEnabled(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
            self.drop_frame.setStyleSheet("""
                QFrame#DropFrame {
                    background-color: #3e4259;
                    border: 2px solid #a6da95;
                    border-radius: 12px;
                }
            """)
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.drop_frame.setStyleSheet("""
            QFrame#DropFrame {
                background-color: #363a4f;
                border: 2px dashed #5b6078;
                border-radius: 12px;
            }
            QFrame#DropFrame:hover {
                border: 2px dashed #8aadf4;
                background-color: #3e4259;
            }
        """)

    def dropEvent(self, event):
        self.dragLeaveEvent(event) # Reset style
        if not self.ocr:
            self.status_label.setText("Please wait for initialization to complete...")
            return

        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files:
            self.start_ocr(files[0])

    def browse_file(self):
        if not self.ocr:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image or PDF", "", "Images and PDFs (*.png *.jpg *.jpeg *.bmp *.pdf);;All Files (*)"
        )
        if file_path:
            self.start_ocr(file_path)

    def start_ocr(self, file_path):
        self.status_label.setText(f"Processing: {os.path.basename(file_path)} ... 0%")
        self.status_label.setStyleSheet("color: #eed49f;")
        self.result_text.clear()
        self.browse_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        
        self.progress.show()
        self.progress.setMinimum(0)
        self.progress.setMaximum(100)
        self.progress.setValue(0)

        self.worker = OCRWorker(self.ocr, file_path)
        self.worker.progress_update.connect(self.on_progress)
        self.worker.finished.connect(self.on_ocr_complete)
        self.worker.error.connect(self.on_ocr_error)
        self.worker.start()

    def on_progress(self, percent):
        self.progress.setValue(percent)
        self.status_label.setText(f"Processing... {percent}%")

    def on_ocr_complete(self, output_lines, msg):
        self.progress.setValue(100)
        self.browse_btn.setEnabled(True)
        if output_lines:
            self.result_text.setPlainText("\n".join(output_lines))
            self.status_label.setText(msg)
            self.status_label.setStyleSheet("color: #a6da95;")
            self.export_btn.setEnabled(True) # Enable PDF download
        else:
            self.result_text.setPlainText("No text detected in the file.")
            self.status_label.setText(msg)
            self.status_label.setStyleSheet("color: #f5a97f;")

    def on_ocr_error(self, err_msg):
        self.progress.hide()
        self.browse_btn.setEnabled(True)
        self.result_text.setPlainText(f"Error:\n{err_msg}")
        self.status_label.setText("An error occurred during OCR.")
        self.status_label.setStyleSheet("color: #ed8796;")

    def save_pdf(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save OCR Results as PDF", "OCR_Results.pdf", "PDF Files (*.pdf)"
        )
        if file_path:
            try:
                from PyQt6.QtGui import QTextDocument, QFont
                
                # Create a fresh document for printing so we don't inherit the tiny UI pixel fonts
                doc = QTextDocument()
                doc.setPlainText(self.result_text.toPlainText())
                font = QFont("Consolas", 12) # Use a proper point size (12pt)
                doc.setDefaultFont(font)
                
                # ScreenResolution prevents high-DPI scaling issues that make text microscopic
                printer = QPrinter(QPrinter.PrinterMode.ScreenResolution)
                printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                printer.setOutputFileName(file_path)
                
                # Print the new standalone document
                doc.print(printer)
                
                QMessageBox.information(self, "Success", f"Results successfully saved to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save PDF:\n{str(e)}")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = ModernOCRApp()
    window.show()
    sys.exit(app.exec())