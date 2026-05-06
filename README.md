# PaddleOCR Studio

PaddleOCR Studio is a modern, standalone desktop application for performing Optical Character Recognition (OCR) on images and PDF documents. Built with Python and PyQt6, it leverages the powerful `paddleocr` library to extract text with high accuracy. 

The application features a sleek, dark-themed user interface (inspired by Catppuccin Macchiato) and supports drag-and-drop functionality for an intuitive user experience.

## Features

- **Multi-Language Support**: Extract text in Arabic, Urdu, and English.
- **File Support**: Works with standard image formats (`.png`, `.jpg`, `.jpeg`, `.bmp`) as well as multi-page PDF documents.
- **Smart Paragraph Detection**: Automatically formats the output by intelligently detecting new paragraphs and merging hyphenated words across lines.
- **PDF Export**: Save your final OCR results directly into a clean, standalone PDF file.
- **Modern UI**: A responsive, non-blocking interface that processes documents in the background while displaying real-time progress.
- **Drag & Drop**: Easily drag and drop files directly into the application window to start processing.

## Prerequisites

Ensure you have Python 3.8 or higher installed on your system.

## Installation

1. **Clone the repository** (or download the source code):
   ```bash
   git clone https://github.com/yourusername/PaddleOCR-Studio.git
   cd PaddleOCR-Studio
   ```

2. **Install PaddlePaddle**:
   PaddleOCR requires the PaddlePaddle framework. Install the CPU version (or refer to the [official documentation](https://www.paddlepaddle.org.cn/en/install/quick) for GPU support):
   ```bash
   python -m pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```

3. **Install the remaining dependencies**:
   Install the packages listed in the `requirements.txt` file:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Run the application**:
   ```bash
   python PaddleOCR.py
   ```

2. **Using the app**:
   - Wait for the AI models to initialize (indicated by the status message at the bottom).
   - Select your target language from the dropdown menu at the top.
   - Drag and drop an image or PDF into the dashed drop zone, or click **Browse Files** to manually select a document.
   - Wait for the processing to finish. Progress will be indicated by the status bar.
   - Once complete, you can review the extracted text in the main text area.
   - Click **📄 Download PDF** to save the formatted results.

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## License

This project is licensed under the MIT License.
