# AI Equity Research Assistant

Search NVIDIA and AMD’s annual reports and compare what the companies disclosed across fiscal years. Each finding includes a supporting quote and a link to the original SEC filing.

[View the screenshot demo](demo.md) · [View evaluation results](#evaluation)

## Motivation

My experience as an equity research analyst shaped this project. When comparing annual reports, I often need to find the few lines that answer a question and read them in context. I built this tool to make that search faster and keep the source attached to each finding.

A good use for the tool is to compare what a company reported across years, look up named products or manufacturing partners, or see which risks a company disclosed. It also shows when the available passages don’t establish a specific fact. 

## Example

**Which Instinct GPUs does AMD say its large customers and equipment manufacturers deployed in FY2024 and FY2025?**

| Filing | Finding | Supporting excerpt |
| --- | --- | --- |
| AMD FY2024 | Customers deployed **AMD Instinct MI300X** GPUs. | “large hyperscaler customers, OEMs and ODMs deployed our AMD Instinct™ MI300X GPUs.” [SEC filing](https://www.sec.gov/Archives/edgar/data/2488/000000248825000012/amd-20241228.htm#i28398ba5d4ad4cb2864e07e4242b140b_13) |
| AMD FY2025 | Customers deployed **AMD Instinct MI350X Series** GPUs. | “large hyperscale customers, OEMs and ODMs deployed our AMD Instinct™ MI350X Series GPUs.” [SEC filing](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm#i597c59c6d5f1435f9e98177202b657fc_13) |

## Filing coverage

The search index contains **1,047 passages** from four NVIDIA and AMD annual reports. It covers Item 1 (Business), Item 1A (Risk Factors), and Item 7 (Management’s Discussion and Analysis, or MD&A). The **176 MD&A passages** include prose and subsection headings. Tables are excluded.

| Company | Fiscal year | SEC filing |
| --- | --- | --- |
| NVIDIA | FY2026 | [10-K](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm) |
| NVIDIA | FY2025 | [10-K](https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm) |
| AMD | FY2025 | [10-K](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm) |
| AMD | FY2024 | [10-K](https://www.sec.gov/Archives/edgar/data/2488/000000248825000012/amd-20241228.htm) |

[Filing manifest](filings.json)

## How it works

```mermaid
flowchart TD
    subgraph Build["Build the filing index"]
        SEC["SEC EDGAR<br/>Four annual reports"]
        Ingest["Python and MiniLM<br/>Extract passages and compute embeddings"]
        Index["Private S3<br/>Passages, vectors, and manifest"]
        SEC --> Ingest --> Index
    end

    Browser["Reviewer browser"] -->|"Question, selected filings, and access code"| Lambda["AWS Lambda<br/>Validate the request"]
    Index --> Lambda
    Lambda --> Retrieve["Search each selected filing<br/>Hybrid retrieval and sentence reranking"]
    Retrieve --> Draft["Amazon Nova Lite on Bedrock<br/>Draft findings and select excerpts"]
    Draft -->|"Cited findings"| Verify["Check that quotes support the findings<br/>and that findings address the question"]
    Draft -->|"Empty draft"| Reply["Return an answer, a partial answer,<br/>or insufficient evidence"]
    Draft -->|"Retry yields no usable citations"| Check["Check whether the evidence can answer"]
    Check -->|"Evidence is insufficient"| Reply
    Check -->|"Evidence supports an answer"| Error["Report the drafting error"]
    Verify --> Reply
```

- **Index the filings.** Python and Beautiful Soup extract text from Business, Risk Factors, and MD&A and split it into overlapping passages. A MiniLM encoder running in ONNX Runtime converts each passage to a vector. [Ingestion](ingest.py) · [Encoder](encoder.py)
- **Find relevant passages.** The app searches each selected filing using both embedding similarity and keyword matches. It reranks the shortlist by how closely the best sentence in each passage matches the question, keeps three passages per filing, and adds nearby context where available. [Retrieval](app.py)
- **Draft and check the answer.** Amazon Nova Lite drafts findings and selects excerpts. The app checks whether each displayed quote supports its finding and whether the finding answers the question. If a citation fails verification, the app can make one revision pass using excerpts from the same filing, then verify the revised findings. It returns a partial answer when only some selected filings support an answer. [Lambda handler](lambda_function.py)
- **Serve the app.** Docker packages the application for AWS Lambda. A private S3 bucket holds the filing index and a counter that caps the demo at 100 Bedrock calls between manual resets. [Reviewer page](index.html) · [Dockerfile](Dockerfile)

## Evaluation

I ran the 30-question regression suite and eight new MD&A questions locally with Amazon Bedrock. After deployment, I ran three smoke tests against AWS Lambda using the expanded index in S3.

| Check | Regression suite | MD&A suite |
| --- | ---: | ---: |
| Expected answer status and filing coverage | 30/30 | 8/8 |
| Labeled passage ranked in the top three, per filing check | 28/30 | 6/8 |
| Returned findings with quotes and SEC links that matched the index | 34/34 | 12/12 |
| Targeted checks for expected facts and supporting quotes | 4/4 | 1/1 |

The targeted content checks cover five questions. The quote and link checks confirm that the displayed evidence matches the indexed filing text.

**AWS smoke tests passed 3/3.** The deployed app cited MD&A for AMD’s approximately $440 million in net inventory and related charges tied to the Instinct MI308, compared the Instinct GPUs deployed in FY2024 and FY2025, and returned insufficient evidence when asked to identify AMD’s largest MI300X customer.

[Regression questions](eval/questions_v1_1.jsonl) · [MD&A questions](eval/questions_mda.jsonl) · [Evaluation runner](eval/run_dev.py) · [Release history](https://github.com/pauljchi/ai-equity-research/releases)

## Run locally

From the repository root in Windows PowerShell, create a Python 3.12 virtual environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Download the tokenizer and ONNX model from the revision used by `encoder.py`.

```powershell
$modelSource = 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/10dbd2f06a8baf40ad285b037eda610c1b9a57c'
New-Item -ItemType Directory -Path .\models -Force | Out-Null

curl.exe --fail --location --output .\models\tokenizer.json "$modelSource/tokenizer.json"
curl.exe --fail --location --output .\models\model.onnx "$modelSource/onnx/model.onnx"
```

Replace `you@example.com` with your email for the SEC request headers, then build the index and run a search.

```powershell
$env:SEC_CONTACT_EMAIL = 'you@example.com'
.\.venv\Scripts\python.exe .\ingest.py --all
.\.venv\Scripts\python.exe .\app.py --filing nvda-2026 --question "Which foundries does NVIDIA name?"
```

Look for a passage naming TSMC and Samsung with a link to NVIDIA’s filing. This command prints the retrieved passages and runs without Bedrock. To preview the reviewer interface with sample data, open `index.html` in a browser.

## Limitations

Answers depend on the passages retrieved from the four indexed filings. The app can miss an answer that is present in a filing or make a claim that goes beyond its quote. Use the displayed evidence and SEC links to check findings before relying on them.