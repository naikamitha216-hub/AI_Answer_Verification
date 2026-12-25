# AI-Assisted Descriptive Answer Verification and Revaluation Recommendation System

## 1. Project Overview
This project helps teachers verify descriptive answers by comparing student answers with a reference answer key.

## 2. Objectives
- Extract text from uploaded answer key and student answer sheet PDFs.
- Compare student answers with reference answers.
- Calculate word-matching accuracy.
- Check the 97% matching threshold.
- Generate AI-suggested marks.
- Compare suggested marks with the first teacher's marks.
- Recommend revaluation when the marks difference reaches the configured threshold.

## 3. Main Features
- Upload answer key and student answer sheet PDFs.
- Extract text using OCR.
- Perform question-wise answer comparison.
- Display matching accuracy and suggested marks.
- Compare teacher marks with suggested marks.
- Flag answers for possible revaluation.

## 4. Technologies Used
- Python
- Flask
- Tesseract OCR
- HTML
- CSS
- JavaScript
- MySQL (planned)

## 5. Project Workflow
1. Upload the answer key and student answer sheet.
2. Extract text using OCR.
3. Separate answers question by question.
4. Compare student answers with reference answers.
5. Calculate word-matching accuracy.
6. Generate suggested marks.
7. Compare suggested marks with teacher-awarded marks.
8. Recommend revaluation when the configured threshold is reached.
9. Display the results for teacher review.

## 6. Important Note
This system assists teachers and does not replace them. Suggested marks and revaluation flags are recommendations. The teacher makes the final decision.
