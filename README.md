# Assignment 4: Knowledge Graph Construction for NCU Regulations

## KG Schema Design

### Graph Structure
```
(:Regulation)-[:HAS_ARTICLE]->(:Article)-[:CONTAINS_RULE]->(:Rule)
```

### Node Properties

| Node | Properties |
|------|-----------|
| **Regulation** | `id`, `name`, `category` |
| **Article** | `number`, `content`, `reg_name`, `category` |
| **Rule** | `rule_id`, `type`, `action`, `result`, `art_ref`, `reg_name` |

### Relationship Types
- `HAS_ARTICLE` — Regulation → Article
- `CONTAINS_RULE` — Article → Rule

### Fulltext Indexes
- `article_content_idx` — on `Article.content`
- `rule_idx` — on `Rule.action` and `Rule.result`

### Schema Diagram

```mermaid
graph TD
    R[Regulation<br/>id, name, category] -->|HAS_ARTICLE| A[Article<br/>number, content, reg_name, category]
    A -->|CONTAINS_RULE| RU[Rule<br/>rule_id, type, action, result, art_ref, reg_name]
```

## KG Construction Logic

### Pipeline: `setup_data.py` → `build_kg.py`

1. **PDF Parsing** (`setup_data.py`): Extract articles from 6 NCU regulation PDFs using `pdfplumber`. Two parser modes:
   - `article` mode: matches `Article N` pattern (ncu1-5)
   - `numbered` mode: matches `N.` pattern (ncu6 exam rules)

2. **SQLite Storage**: Structured into `regulations` and `articles` tables.

3. **KG Building** (`build_kg.py`):
   - Creates `Regulation` nodes from SQLite
   - Creates `Article` nodes with full content and links via `HAS_ARTICLE`
   - **Rule Extraction**: For each article, uses the local LLM (`Qwen2.5-3B-Instruct`) to extract structured rules (type/action/result)
   - **Fallback**: If LLM fails or returns empty, regex-based patterns extract penalties, fees, time limits, and requirements
   - **Deduplication**: Rules are deduplicated by `(reg_name, article_number, action[:60], result[:60])`
   - Creates fulltext indexes for retrieval

## Cypher Query Design & Retrieval Strategy

### Dual-Channel Retrieval

The `query_system.py` uses a **typed + broad** retrieval strategy:

**1. Typed Query (Rule-level, high precision):**
```cypher
CALL db.index.fulltext.queryNodes('rule_idx', $search_terms)
YIELD node, score
WHERE score > 0.5
RETURN node.rule_id, node.type, node.action, node.result,
       node.art_ref, node.reg_name, score
ORDER BY score DESC LIMIT 15
```

**2. Broad Query (Article-level, high recall):**
```cypher
CALL db.index.fulltext.queryNodes('article_content_idx', $search_terms)
YIELD node AS art, score
WHERE score > 0.3
OPTIONAL MATCH (art)-[:CONTAINS_RULE]->(r:Rule)
RETURN r.rule_id, r.type, r.action, r.result,
       r.art_ref, r.reg_name, art.content, score
ORDER BY score DESC LIMIT 20
```

**3. DB Fallback (keyword search on SQLite):**
When KG retrieval returns < 3 results, falls back to direct SQLite `LIKE` queries to ensure recall.

### Query Understanding

Questions are analyzed to determine:
- **Aspect**: penalty / time / fee / requirement / permission / condition
- **Subject Terms**: extracted via stop-word removal + compound term detection (e.g., "student ID", "EasyCard", "Physical Education")

### Answer Generation

Retrieved evidence is formatted and sent to the LLM with a grounding prompt that enforces:
- Direct, specific answers
- Exact numbers/durations from evidence
- 1-3 sentence concise output

## Failure Analysis & Improvements

### Known Challenges
1. **LLM JSON reliability**: Qwen2.5-3B sometimes outputs malformed JSON → solved with multi-pattern JSON extraction + regex fallback
2. **Short articles**: Some articles are too brief for meaningful rule extraction → fallback creates a general rule from the entire content
3. **Fulltext search limitations**: Lucene tokenization may miss compound terms → mitigated by dual-channel retrieval and DB fallback
4. **Small model capacity**: 3B parameter model has limited reasoning → compensated with detailed prompts and structured evidence formatting

### Improvements Made
- Added deterministic regex-based rule extraction as fallback
- Implemented deduplication to prevent redundant rules
- Added DB fallback channel for sparse KG results
- Compound term detection for better query understanding
- Evidence truncation to fit within LLM context window


## Neo4j KG Screenshots

### Screenshot 1: Schema Overview (Regulation → Article → Rule)
![Schema](screenshot1.png)

### Screenshot 2: Regulation → Articles (NCU Exam Rules)
![Articles](screenshot2.png)

### Screenshot 3: Article → Rules (Rule 4 detail)
![Rules](screenshot3.png)

### Screenshot 4: Full Chain – Regulation → Article → Rule (Rule 5)
![Full Chain](screenshot4.png)


## How to Run

```bash
# 1. Start Neo4j
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest

# 2. Setup environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# 3. Run pipeline
python setup_data.py
python build_kg.py
python query_system.py    # optional manual test
python auto_test.py       # benchmark evaluation
```
