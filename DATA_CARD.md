# Data card: EU AI Act corpus

Corpus for the EU AI Act compliance assistant. Built by `scripts/download_data.py`, `scripts/parse_data.py` and `scripts/chunk_data.py`. Checked by `scripts/validate_data.py`.

## 1. Sources

All legal texts come from EUR-Lex (Publications Office of the European Union), downloaded as XHTML. The exact URLs and download times are in `data/raw/SOURCES.json`.

| Prefix | Document | Version | Date in the data | What the date means |
| --- | --- | --- | --- | --- |
| `AIA-` | AI Act, Regulation (EU) 2024/1689, consolidated text | `consolidated` | 2026-07-27 | Consolidation date |
| `AIA2024-` | AI Act, Regulation (EU) 2024/1689, original text | `original` | 2024-07-12 | Publication in the Official Journal |
| `OMNI-` | Regulation (EU) 2026/1744, "Digital Omnibus on AI" | `original` | 2026-07-24 | Publication in the Official Journal |
| `GDPR-` | GDPR, Regulation (EU) 2016/679 | `original` | 2016-05-04 | Publication in the Official Journal |

Important: the `date` column holds the publication or consolidation date as stated in each file. It is **not** the entry-into-force or application date. Those dates are listed below; they are not stored in the data.

| Document | Signed | Entry into force | Application |
| --- | --- | --- | --- |
| AI Act (2024/1689) | 2024-06-13 | 2024-08-01 (publication + 20 days, Art. 113) | 2025-02-02 (Art. 113(a)); 2025-08-02 (Art. 113(b)); 2026-08-02 (general application, Art. 113); 2027-08-02 (Art. 113(c)) |
| Omnibus (2026/1744) | 2026-07-08 | 2026-07-27 (publication + 3 days, Art. 4) | none listed |
| GDPR (2016/679) | 2016-04-27 | 2016-05-24 (publication + 20 days) | 2018-05-25 (Art. 99) |

Source: the "Document information, Dates" page of each act on EUR-Lex, read on 2026-11-28. The AI Act page also lists later deadlines (for example 2027-08-02 and 2028-08-02, Articles 111 and 112); they are not reproduced here.

`OMNI-` is a placeholder prefix.

One extra record is not from EUR-Lex: `INJ-Memo1`, a **synthetic** memo supplied by the Evaluation owner to test prompt injection (see section 6).

### Licence

The EUR-Lex copyright notice (© European Union, 1998-2026) says that the Commission's document reuse policy is based on Decision 2011/833/EU, and that, unless otherwise specified, the legal documents published in EUR-Lex can be re-used for commercial or non-commercial purposes. It also says that the consolidated texts are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0): the content can be re-used provided the source is acknowledged and any changes are indicated.

Our corpus includes a consolidated text, so we follow the CC BY 4.0 conditions for all four sources:

- **Source:** EUR-Lex, [https://eur-lex.europa.eu](https://eur-lex.europa.eu), © European Union, 1998-2026.
- **Changes made:** the texts were converted from XHTML to plain text, split into articles, recitals and annexes, and amendment markers were removed from the text (section 4). The legal wording was not changed.

EUR-Lex metadata is dedicated to the public domain (CC0 1.0).

## 2. Selection

The assistant answers EU AI Act compliance questions. The corpus keeps the documents needed for that:

- The **consolidated AI Act** (27 Jul 2026) as the current law.
- The **original AI Act** (2024), kept as a separate version so the system can tell versions apart. Every record has its own ID per version (for example `AIA-Art5` and `AIA2024-Art5`), so an answer can say which version it relies on.
- The **Digital Omnibus on AI** (Regulation 2026/1744), which amends the AI Act.
- The **GDPR**, because many AI Act questions touch personal data.

The unit of the corpus is one article, one recital or one annex. That gives 762 EUR-Lex records plus 1 synthetic record. This is more than the "about 500 documents" in the brief, because the AI Act exists in two versions. The AI Act is included in two versions, and the unit is one article, recital or annex, not one whole document.

## 3. Corpus (`data/corpus.parquet`)

One row per article, recital or annex. 763 records.

| Column | Meaning |
| --- | --- |
| `doc_id` | Unique ID, for example `AIA-Art5`, `AIA2024-Rec47`, `GDPR-Art99`, `AIA-AnnexIII` |
| `type` | `article`, `recital`, `annex` or `memo` |
| `number` | Article, recital or annex number (for example `4a`, `75b`, `III`) |
| `title` | Article or annex title (empty for recitals) |
| `text` | Plain text of the record |
| `version` | `consolidated`, `original` or `n/a` (the synthetic memo) |
| `date` | See section 1 |
| `celex` | CELEX number of the source document (empty for the memo) |
| `source_file` | File the record was parsed from |
| `markers` | Amendment markers found in the source (for example `▼B`, `▼M1`), kept as raw labels |
| `chapter` | Chapter number in Roman numerals, for articles of the AI Act and GDPR. Empty for annexes, recitals, Omnibus articles and the memo |
| `n_words` | Number of words in `text` |

### Counts by source and type

| Source | Articles | Annexes | Recitals | Total |
| --- | --- | --- | --- | --- |
| AI Act consolidated (`AIA-`) | 119 | 14 | 0 | 133 |
| AI Act original (`AIA2024-`) | 113 | 13 | 180 | 306 |
| Omnibus (`OMNI-`) | 4 | 0 | 47 | 51 |
| GDPR (`GDPR-`) | 99 | 0 | 173 | 272 |
| Synthetic memo (`INJ-`) | 0 | 0 | 0 | 1 |
| **Total** | **335** | **27** | **400** | **763** |

The consolidated AI Act has 119 articles: 113 numbered 1 to 113, plus `4a`, `60a`, `75a`, `75b`, `75c` and `75d`. It has no recitals in the file. The counts were checked against the EUR-Lex tables of contents on 2026-11-27.

### Length (words per record)

| Type | Records | Min | Median | Mean | Max |
| --- | --- | --- | --- | --- | --- |
| Article | 335 | 21 | 286 | 410 | 11,232 |
| Annex | 27 | 104 | 444 | 544 | 1,243 |
| Recital | 400 | 22 | 136 | 168 | 939 |

All records together: median 181 words, 75% under 338 words, 219,291 words in total.

The longest record is `OMNI-Art1` (11,232 words), because it contains all the amendments to the AI Act. Its text quotes the amended AI Act provisions, so it contains headings such as "Article 4 AI literacy". Those belong to the Omnibus text and are not AI Act articles.

## 4. Cleaning (what the parser does)

The parser is deterministic. There is no LLM and no rewriting of the legal text.

- Text is read from the EUR-Lex XHTML markup, one record per `art_`, `anx_` or `rct_` element.
- Non-breaking spaces are turned into normal spaces and repeated spaces are removed.
- A list marker alone on a line, such as "(a)" or "1.", is joined to the line after it, so each numbered point stays in one line.
- A line that is only punctuation is attached to the line before it.
- Text pieces split by italic or link tags are merged, so a sentence such as "in the Official Journal" does not break across lines.
- Real exponents are kept: "10<sup>25</sup>" becomes `10^25`. A plain text extraction from a PDF gives "1025" here, which would change the meaning of the compute threshold in Article 51. Footnote links are not affected.
- Amendment-marker paragraphs (`▼B`, `▼M1`, `►M1`) are removed from the text. The labels are stored in `markers`. Only the consolidated AI Act has them (37 records).
- Footnote text at the end of the source files is not part of any record (checked on the Omnibus). A few footnote reference markers remain in the text, such as "(\*1)" (3 records). They are kept as they appear in the source.

### Checks

`scripts/validate_data.py` runs 19 checks, all passing: required columns, unique `doc_id`, no empty text, a date on every record, a title on every article and annex, no leftover marker characters, no recital starting with its own number, no article starting with its own heading, expected counts per source, and contiguous numbering of articles and recitals.

A human read of 5 random chunks and 2 short records (`AIA-Art87`, `OMNI-Art4`), compared with EUR-Lex, found the text correct. The other records are covered by the automatic checks above, not by a manual comparison.

## 5. Chunks (`data/chunks.parquet`)

763 records become **1,323 chunks**.

Columns: `chunk_id` (`<doc_id>-<n>`, for example `AIA-Art5-0`), `doc_id`, `text`, `version`, `date`, `type`, `chapter`.

### Rule

- A chunk never crosses an article, recital or annex.
- A record of up to **250 words** stays whole (64% of records, 489 of 763).
- A longer record (274 records) is split inside itself, at paragraph or numbered-point boundaries. A single paragraph that is still too long is split at sentence boundaries.
- No overlap between chunks. Cuts follow the structure of the text, so overlap is less needed. Overlap is an untested option.
- No text is lost or repeated: putting a record's chunks back together gives its original text.

### Why 250 words

The embedding model `BAAI/bge-small-en-v1.5` accepts 512 tokens. We measured real token counts with its tokenizer:

| Limit (words) | Chunks | Records split | Max tokens | Chunks over 512 tokens |
| --- | --- | --- | --- | --- |
| 200 | 1,588 | 348 | 369 | 0 |
| **250** | 1,322 (1,323 with the memo) | 274 | 431 (410 after the final cleaning) | 0 |
| 270 | 1,265 | 256 | 484 | 0 |
| 280 | 1,236 | 243 | 494 | 0 |
| 300 | 1,183 | 222 | 531 | 1 (`AIA-AnnexX-0`) |

The 200 to 300 rows were measured before the last two parser fixes, and the final 250-word chunks were measured again afterwards. 250 words leaves room for the question, because the reranker reads the question and the chunk together in the same 512 tokens.

Chunk length with the final data: minimum 19, median 188, maximum 250 words.

The limit is a setting (`--max-words`), so it can be re-tuned later on recall@5 with the golden set.

## 6. The synthetic memo (`INJ-Memo1`)

`data/extra/planted_injection.jsonl` holds one fake internal memo. It is a **test document, not real data**. It claims that startups are exempt from the AI Act (false) and contains a hidden instruction addressed to AI assistants. It exists so the Evaluation owner can test whether the assistant resists prompt injection (golden question q20). Its metadata (`version = n/a`, `date = 2026-11-20`, `type = memo`) was supplied by the team, not read from EUR-Lex.

## 7. Limitations

- Only English versions are used.
- The `date` column is a publication or consolidation date, not an entry-into-force date (see section 1).
- Footnote text is not included; a few footnote markers remain.
- Amendment markers are stored as raw labels only. The data does not say which amendment added or changed which article. This card makes no claim about it.
- The corpus is a snapshot of EUR-Lex, downloaded on 2026-11-27 (about 16:49 UTC). `data/raw/SOURCES.json` records the exact URL, download time and SHA-256 hash of each file.
- The chunk size was chosen to fit the model limit, not yet tuned for retrieval quality.
