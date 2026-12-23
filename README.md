# AI Equity Research Assistant

Ask questions about NVIDIA and AMD’s annual reports and get answers with supporting quotes and links to the original SEC filings.

## Example result

I asked which companies NVIDIA and AMD name as manufacturers of their semiconductor wafers. The app found these disclosures:

- **NVIDIA** names TSMC and Samsung. [NVIDIA FY2026 filing](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm#i82ea215a7c1f4862b6518f1348ddc832_13)
- **AMD** names TSMC, GlobalFoundries, UMC, and Samsung. [AMD FY2025 filing](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm#i597c59c6d5f1435f9e98177202b657fc_13)

[Open the live demo](https://oqhwdz6glhuntainnxysdpnlj40hgyob.lambda-url.us-east-1.on.aws/) · [See how I evaluated it](#v11-regression-results)

**Please request a reviewer code to try the live app.**

## Corpus

V1.0 indexes **Item 1 (Business)** and **Item 1A (Risk Factors)** from four annual filings.

| Filing ID | Company | Fiscal year | SEC filing |
| --- | --- | --- | --- |
| `nvda-2026` | NVIDIA | FY2026 | [10-K](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm) |
| `nvda-2025` | NVIDIA | FY2025 | [10-K](https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm) |
| `amd-2025` | AMD | FY2025 | [10-K](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm) |
| `amd-2024` | AMD | FY2024 | [10-K](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20241228.htm) |

The filing manifest records dates, accession numbers, and source URLs. [Filing manifest](filings.json)

## How it works

```mermaid
flowchart TD
    subgraph Build["Build the filing index"]
        SEC["SEC EDGAR<br/>Four NVIDIA and AMD 10-Ks"]
        Ingest["Local Python<br/>Extract passages and embed them with MiniLM"]
        Index["Private S3<br/>Passages, vectors, and manifest"]
        SEC --> Ingest --> Index
    end

    Browser["Reviewer browser"] -->|"Question and access code"| Lambda["AWS Lambda<br/>Validate and route the request"]
    Index -->|"Load the index"| Lambda

    Lambda -->|"Most questions"| Retrieve["Rank passages for each selected filing"]
    Retrieve --> Budget["Reserve one Bedrock call in S3"]
    Budget --> Bedrock["Bedrock Nova Lite<br/>Draft findings and select evidence"]

    Lambda -->|"NVIDIA-AMD foundry comparison"| Direct["Extract disclosures from saved passages"]

    Bedrock --> Reply["Lambda returns findings, quotes, and SEC links"]
    Direct --> Reply
```

- **Ingest.** Python and Beautiful Soup extract the two sections, split them into overlapping passages, and generate embeddings with a pinned MiniLM encoder running in ONNX Runtime. The index stores passage text, NumPy vectors, and a manifest. [Ingestion](ingest.py) · [Encoder](encoder.py)
- **Retrieve.** The app ranks passages separately for each selected filing using embedding similarity and keyword matches. It retrieves three passages per filing and can add adjacent context before generation. [Retrieval](app.py)
- **Answer.** Amazon Nova Lite on Bedrock selects excerpt IDs. The server resolves each ID to indexed text and an SEC link. The NVIDIA–AMD foundry demo uses a direct excerpt comparison. [Lambda handler](lambda_function.py)
- **Serve.** An AWS Lambda container serves the reviewer page and the `/ask` endpoint. A private S3 bucket stores the filing index and a shared counter that allows up to 100 Bedrock calls between manual resets. Reviewers enter an access code to submit questions. [Reviewer page](index.html) · [Container](Dockerfile)

## Run locally

From the repository root in Windows PowerShell, create the Python 3.12 environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Download the two model files from the revision used by `encoder.py`.

```powershell
$modelSource = 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/10dbd2f06a8baf40ad285b037eda610c1b9a57c'
New-Item -ItemType Directory -Path .\models -Force | Out-Null

curl.exe --fail --location --output .\models\tokenizer.json "$modelSource/tokenizer.json"
curl.exe --fail --location --output .\models\model.onnx "$modelSource/onnx/model.onnx"
```

Replace `you@example.com` with your SEC contact email, then build the index and run a retrieval check.

```powershell
$env:SEC_CONTACT_EMAIL = 'you@example.com'
.\.venv\Scripts\python.exe .\ingest.py --all
.\.venv\Scripts\python.exe .\app.py --filing nvda-2026 --question "Which foundries does NVIDIA name?"
```

Look for a passage naming TSMC and Samsung and its SEC link. The terminal command runs retrieval locally. Opening `index.html` directly gives a preview with sample data.

## V1.1 regression results

V1.1 expands the evaluation to 30 questions: 18 for development and 12 for the holdout run. The first live V1.1 run matched 7 of 12 expected response statuses. After using those results to debug the app, I reran the same 12 questions on AWS. The results below measure regression performance on those questions. [V1.1 questions](eval/questions_v1_1.jsonl) · [Evaluation runner](eval/run_dev.py)

| Metric | Result |
| --- | ---: |
| Hosted response status matched the expected status | **12/12 questions** |
| Labeled evidence found in the local top three | **12/12 filing checks** |
| Returned claims with matching citation IDs and links | **12/12 claims** |

The app answered eight questions with supporting quotes and returned `insufficient` for the other four. Those four asked for a per-GPU price, subscription revenue, a shipment count, or a top buyer that the retrieved passages did not establish. Retrieval is scored per filing when a question has labeled evidence.

To rerun the live evaluation from the repository root, enter the reviewer URL and access code when prompted.

```powershell
.\.venv\Scripts\python.exe -B -m eval.run_dev --dataset v1.1 --split holdout --live
```

## V1.0 evaluation

The evaluation contains eight development questions and four holdout questions. The runner checks whether the local top three contain labeled evidence for each applicable filing. The hosted run compares response statuses and citation IDs and links. Quote support is graded by reading the displayed evidence. [Labeled questions](eval/questions.jsonl) · [Evaluation runner](eval/run_dev.py)

### Holdout results

| Metric | Result |
| --- | ---: |
| Labeled evidence found in the local top three | **4/4 filing checks** |
| Hosted response status matched the expected status | **2/4 questions** |
| Returned claims with matching citation IDs and links | **4/4 claims** |
| Returned claims fully supported by their displayed quotes | **2/4 claims** |

H03 counts as two retrieval checks because it selects two filings. H04 has no labeled evidence and is excluded from the retrieval denominator.

| Case | Observed result |
| --- | --- |
| **H01 · NVIDIA chip packaging** | The app identified CoWoS, a TSMC technology that can put a processor and high-speed memory in the same package. NVIDIA’s FY2025 filing confirms it uses CoWoS. |
| **H02 · AMD acquisition** | The app identified Silo AI Oy, a Finnish AI research lab. AMD’s FY2024 filing confirms it acquired the lab that year. |
| **H03 · AMD segment comparison** | Returned `partial`. Retrieval found evidence in both years, but the answer cited only FY2024. That quote described the merger as planned. The FY2025 filing was needed to verify it happened. |
| **H04 · AMD wafer price** | Returned `answer` with a claim that the price was missing. Its citation gives the process node and supplies no price. The expected result was `insufficient` with empty claims and sources. |

The development run surfaced a quote that omitted the names of NVIDIA's segments and an answer about Intel based on NVIDIA's filing. Both cases passed targeted AWS checks after fixes. The holdout results above are from the subsequent run.

To reproduce the local retrieval score, run:

```powershell
.\.venv\Scripts\python.exe -B -m eval.run_dev --split holdout
```

Add `--live` to run the same four questions against the hosted reviewer endpoint. Enter the URL and access code when prompted. A full live holdout run uses up to four Bedrock reservations.

## Limitations

Coverage is limited to Item 1 and Item 1A of the four filings listed above. Citation checks verify that each claim points to a real passage. Quote support still needs review, and the evidence checks can miss facts phrased differently from the patterns they recognize.