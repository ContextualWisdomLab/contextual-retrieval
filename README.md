# Contextual Retrieval 개선본

[Anthropic의 Contextual Retrieval 연구](https://www.anthropic.com/research/contextual-retrieval)를 바탕으로 작성한 독립 구현입니다. Anthropic 공식 배포판이 아닙니다.

Python 3.10+. PDF 입력은 `pdfplumber`와 `pypdf`가 필요합니다. EPUB 텍스트 추출은 표준 라이브러리만 사용합니다.

```sh
python -m pip install pdfplumber pypdf
python Contextual_Retrieval.py --test
python -m unittest -v test_contextual_retrieval
python test_sample_pdf.py examples/women-stressors.pdf
python Contextual_Retrieval.py --pdf examples/women-stressors.pdf --epub examples/women-stressors.epub --query "What proportion did topic 2 account for?" --embedder local --contextualizer local
```

위 CLI는 로컬 검색 확인용입니다. 로컬 기본값은 메타데이터 기반 맥락, 해시 벡터, 어휘 기반 재순위이며 LLM 방식의 품질을 검증하지 않습니다.

승인된 문서에 한해 실제 LLM 맥락과 의미 임베딩을 사용할 수 있습니다. 예:
```sh
python Contextual_Retrieval.py --pdf paper.pdf --query "What proportion did topic 2 account for?" --contextualizer anthropic --embedder sentence-transformers --embed-model BAAI/bge-m3
```
이 예는 첨부 문서에서 추출한 전체 텍스트를 Anthropic으로 보내므로 문서 반출 정책을 확인하세요. Claude 인증은 환경 변수로만 전달합니다. Sentence Transformers와 모델은 사전 설치가 필요하며, 모델 캐시가 비어 있으면 다운로드할 수 있습니다. 폐쇄망에서는 로컬 모델 경로를 지정하거나 사전에 준비한 Ollama 모델을 사용하세요. 원본 문서가 모델 입력 한도를 넘으면 자동 절단·요약하지 않습니다. Claude의 캐시 생성·재사용 토큰 집계는 실제 API 응답에만 의존합니다.

## 동작과 제한

- PDF와 EPUB에서 추출한 텍스트 전체를 공통 문서 맥락으로 쓰되, 검색과 인용은 페이지·표 행·스파인 단위 청크를 유지합니다. DOCX CLI도 같은 방식으로 소스 ID를 부여합니다.
- 기본 소스 ID는 파일의 정규 절대 경로에서 정합니다. 동일 경로에 개정본을 넣고 같은 인덱스에 다시 등록하면 이전 청크 전체가 교체됩니다. 파일 이동 후에도 동일성을 유지해야 하면 PDF/EPUB 로더의 `doc_prefix`에 호출자가 지속 관리하는 고유 ID를 넣으세요. 이미 저장된 이전 버전 인덱스에는 이 ID가 없으므로 원본에서 재색인하세요.
- EPUB은 본문과 스파인에 연결된 보조 표의 텍스트를 읽습니다. 이미지 OCR, 그림 해석, 모든 PDF 레이아웃 복원, EPUB 그림 분석은 구현하지 않았습니다.
- 이 패키지는 수정 코드, 모의 API 계약 테스트, 원본 PDF를 인자로 받는 회귀 스크립트만 제공합니다. 실제 Claude·임베딩·Cohere 호출과 검색 향상률은 이 검증에서 확인하지 않았습니다.

## 이번 검증

- 내장 테스트 11개와 회귀 테스트 4개 통과.
- 첨부 PDF: 40쪽에서 영역·표 행 107개, Table 5의 32개 행과 원본 페이지 출처 유지. 90° 회전한 본문 페이지에서 4개 영역을 복원. 같은 이름의 서로 다른 문서와 같은 경로의 짧은 개정본 검증 통과.
- 첨부 EPUB: 본문·보조 자료 7개, 청크 203개. PDF+EPUB 동시 입력: 114개 단위, 청크 413개.


## 재현용 논문

`examples/`의 PDF·EPUB는 사용자가 제공한 논문 파일을 바이트 변경 없이 수록한 것입니다.

Kim Jungsu, Seongho Bae, Hyunjung Song, and Lee Sukjun (2021).
*Daily life and women’ stressors through a structural topic modeling application of online messages*.
Cogent Social Sciences 7(1), 1962043. [원문 DOI](https://doi.org/10.1080/23311886.2021.1962043).
© 2021 The Author(s). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
파일명만 정리했습니다. 이 표기는 논문에만 적용되며 코드 라이선스를 지정하지 않습니다.
