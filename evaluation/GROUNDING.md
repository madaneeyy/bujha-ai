# Grounding evaluation — run 20261202T083854Z

* Dataset: `evaluation\datasets\document_retrieval_eval_dataset.json`, 32 questions
* Generator: openai/gpt-oss-120b (groq, temperature 0); judge: qwen/qwen3.8-27b (temperature 0)
* Retrieval: production document retriever, equal-weight RRF, reranker off, top 5
* Code: commit `764cc0a4a0` (uncommitted changes)

## Summary

| Metric | Value |
|---|---:|
| Answers with at least one citation | 32 / 32 |
| Claims (sentences / bullets) | 149 |
| Citation coverage (cited claims / claims, mean per answer) | 0.6776 |
| Invalid citations (non-existent evidence numbers) | 0 |
| Supported rate (mean per answer) | 0.6448 [0.5047, 0.7792] |
| Partially supported rate | 0.3372 |
| Unsupported rate | 0.0180 |
| Fully grounded answers (all cited claims supported) | 0.5000 |
| Truncated answers | 0 |

## Interpretation

* **Citations are always present and always valid**: every answer cites
  evidence and no citation points to a non-existent passage. About two
  thirds of the sentences/bullets in an answer carry a citation (0.6776).
* **Outright unsupported claims are rare (1.8% of cited claims)**, but only
  64.5% of cited claims are fully supported (95% CI [50.5%, 77.9%]); 33.7%
  are partially supported.
* **The dominant failure is added specifics**: the answer cites a passage
  that supports its main point but adds plausible details that the passage
  does not contain (e.g. "AdamW, mixed precision, early stopping" in METH03,
  "ImageNet weights" in METH02). This is a known RAG failure mode: the model
  fills in from general knowledge.
* **Methodology questions are least grounded** (0.3667 supported) and
  overview questions most (0.7519); comparison (n=3) and limitation (n=1)
  are too small to interpret.
* **Judge strictness**: several "partial" verdicts concern wording rather
  than content (e.g. "loaded" vs "used"). The judge has not been validated
  against human labels, so treat rates as indicative and compare runs
  relative to each other.

## Possible next steps

* Prompt change: ask the model to state only details present in the cited
  passages, then re-measure (before/after on this script).
* Validate the judge: label a sample of claims by hand, or measure agreement
  with a second judge model.

## Supported rate by query type

| Query type | Answers | Supported rate |
|---|---:|---:|
| comparison | 3 | 1.0000 |
| factual | 13 | 0.6410 |
| limitation | 1 | 0.3333 |
| methodology | 6 | 0.3667 |
| overview | 9 | 0.7519 |

## Unsupported and partially supported claims

* **OV02** (partial, cites [2, 8]): The work includes a unified experimental pipeline, reproducible methodology, and discusses implications for selecting trustworthy models in safety‑critical deployments. — _Passages support reproducibility and deployment insights, but do not explicitly mention a 'unified experimental pipeline'._
* **OV05** (partial, cites [2, 8]): Goal & Scope** – Compare CNN (ResNet‑18), Vision‑Transformer (ViT‑Small) and a sequential model (Vision Mamba) across three domains, measuring not only clean accuracy but also cali — _Passage 8 lists models/datasets but omits specific metrics like temperature scaling and corruption._
* **OV05** (partial, cites [3]): Functional requirements** – Load datasets, preprocess images, train models, evaluate on validation and test sets, compute calibration metrics (ECE, MCE, F1‑score), and test robustn — _Passage 3 lists general metrics but omits specific names (ECE, MCE, F1) and multiple seeds._
* **OV05** (partial, cites [8]): Deliverables** – The report includes chapters on background, problem definition, implementation, testing/verification, and results; the author contributed to metric implementation, — _Passage 8 lists contributions but does not detail the report's chapter structure (background, problem definition, etc.)._
* **OV06** (partial, cites [7]): The project demonstrates that model choice for vision tasks should be based on a combination of accuracy, calibration, and robustness, with the preferred architecture varying by do — _Passage 7 supports model choice and domain variation, but does not explicitly mention 'noisy data' for CIFAR-100._
* **OV06** (partial, cites [5, 6]): The work also provides a reproducible framework for cross‑domain evaluation of vision models. — _Passages 5 and 6 discuss reproducibility and standards, but do not explicitly mention 'cross-domain evaluation'._
* **FACT04** (partial, cites [1, 5]): Temperature scaling was applied as a calibration technique, but the quantitative metrics reported were the four listed above. — _Passages list metrics and mention temperature scaling, but do not state it was applied or link it to the four metrics._
* **FACT05** (partial, cites [3]): The robustness tests applied **Gaussian noise** and **Gaussian blur** to the input images (using several corruption strengths). — _Passage confirms noise and blur but does not mention 'several corruption strengths'._
* **FACT07** (partial, cites [3]): It provides labeled Sentinel‑2 images covering ten land‑use classes, allowing researchers to evaluate how well models handle structured spatial patterns, robustness, and spatial re — _Passage [3] confirms Sentinel-2 and 10 classes, but does not mention structured spatial patterns or robustness._
* **FACT07** (partial, cites [1]): In the described implementation it is used to train, validate and test vision models (e.g., Vision Transformers) and to compare performance across different visual domains. — _Passage [1] confirms train/val/test splits but does not explicitly mention Vision Transformers or cross-domain comparison._
* **FACT10** (partial, cites [3]): CIFAR‑100 and EuroSAT** – after splitting into train/validation/test, images were **resized** and **normalized**, and **augmentation** (e.g., random flips/rotations) was applied ** — _Passage supports resizing/normalization/conservative augmentation but does not specify 'random flips/rotations'._
* **FACT10** (partial, cites [2]): Overall, a reusable preprocessing pipeline performed uniform resizing and normalization across datasets, while augmentation was kept light for the medical images and modest for the — _Passage supports reusable pipeline and uniform application but does not detail augmentation levels per dataset type._
* **METH01** (partial, cites [3]): The experimental pipeline was made identical for every dataset‑model combination by using a single, reusable code base that applied the same preprocessing, training, and evaluation — _Passage supports unified pipeline but does not explicitly mention a 'single, reusable code base'._
* **METH01** (partial, cites [2, 8]): Data handling** – All three visual datasets (CIFAR‑100, EuroSAT, Brain‑MRI) were loaded with the same train/validation/test splits, then images were uniformly resized, normalised a — _Passages confirm splits and resizing/normalization, but do not explicitly state augmentation was applied to all three._
* **METH02** (partial, cites [5]): The model was loaded with pretrained ImageNet weights and then fine‑tuned on each target dataset (CIFAR‑100, EuroSAT, Brain‑MRI) by replacing the final fully‑connected classificati — _Passage [5] mentions pretrained weights but does not specify they are ImageNet weights._
* **METH02** (unsupported, cites [4, 6]): The same data‑preprocessing (resize, normalize) and augmentation steps were applied to every dataset, ensuring that differences in results stem from the model itself rather than im — _Passage [4] states augmentation was applied conservatively or minimally, not identically to every dataset._
* **METH03** (partial, cites [8]): Pretrained weights** were loaded and then fine‑tuned on each target dataset . — _Passage [8] mentions pretrained weights and fine-tuning, but does not explicitly state 'loaded' or 'each target dataset'._
* **METH03** (partial, cites [5]): Images were **split into fixed‑size patches**, which were linearly embedded (patch embedding) and fed to the transformer encoder that applies self‑attention across the patch tokens — _Passage [5] mentions patches and self-attention, but omits 'linearly embedded' and 'transformer encoder' specifics._
* **METH03** (unsupported, cites [5]): Training used the same optimizer (AdamW), learning‑rate schedule, mixed‑precision acceleration, and early‑stopping as the other models, ensuring a fair comparison . — _Passage [5] mentions identical strategies but does not specify AdamW, mixed-precision, or early-stopping._
* **METH04** (partial, cites [4, 8]): The implementation used the same unified training pipeline as the other models in the study, with a classification head adapted for each dataset . — _Passages confirm unified pipeline and training, but do not mention classification heads._
* **METH04** (unsupported, cites [8]): Training regime** – standard epoch‑wise training with batch‑wise updates; the model’s classification head was fine‑tuned per dataset . — _Passage 8 does not mention epoch-wise training, batch updates, or fine-tuning heads._
* **METH05** (partial, cites [3]): The calibrated predictions were evaluated with calibration metrics such as Expected Calibration Error (ECE) and Maximum Calibration Error (MCE), alongside the usual accuracy and F1 — _Passage mentions ECE/MCE but does not mention F1-score or accuracy metrics._
* **METH05** (partial, cites [3]): The study repeated each experiment with five random seeds and reported the averaged metrics with standard deviations, ensuring that the impact of temperature scaling was measured r — _Passage supports seeds/averaging but does not link this to measuring temperature scaling impact._
* **METH06** (partial, cites [5, 7]): The resulting accuracy‑versus‑corruption curves were used as the robustness evaluation metric. — _Passages mention generating robustness curves from accuracy changes, but do not explicitly state they were used as the evaluation metric._
* **RES03** (partial, cites [5]): Dataset & setup** – The MRI scans were resized, normalized and split into train/validation/test sets with minimal augmentation to preserve clinical features. — _Passage mentions resizing/normalization and minimal augmentation, but does not explicitly state train/validation/test split for MRI._
* **RES03** (partial, cites [2, 6]): The pretrained **ResNet‑18** convolutional baseline remained **highly competitive**, achieving accuracy comparable to the transformer and often outperforming it in this low‑data re — _Passages state ResNet-18 is competitive and difference is smaller, but do not explicitly claim it outperformed the transformer._
* **RES03** (partial, cites [2, 6]): The **ViT‑Small** transformer showed a **much smaller gap** to ResNet‑18 than on the other datasets; its advantage disappeared on the MRI task. — _Passages state the difference is smaller, but do not explicitly state ViT-Small's advantage disappeared or was negative._
* **LIMIT01** (partial, cites [2]): Its effectiveness **depends on both the architecture and the dataset**; the same technique can have opposite outcomes on different tasks. — _Passage supports architecture/dataset dependence but does not mention 'opposite outcomes'._
* **LIMIT01** (partial, cites [6, 7]): Consequently, the authors caution that temperature scaling **cannot be assumed to work equally well for every architecture** and must be evaluated case‑by‑case. — _Passages support the caution but do not explicitly state 'evaluated case-by-case'._
* **FUT02** (partial, cites [3]): These additional corruptions are suggested to broaden the evaluation of model stability under more varied degradations. — _Passage lists corruptions but does not explicitly state the purpose is to broaden evaluation of stability._

## Notes

* The judge is an LLM from a different model family than the generator; its labels have not been validated against human judgements.
* Only claims with citations are judged; uncited claims are reported via citation coverage.
* One generated answer per question; generation at temperature 0 is close to, but not guaranteed, deterministic.
