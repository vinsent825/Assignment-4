"""KG builder for Assignment 4 – NCU Regulations (Fast Regex Version).

Schema contract (do NOT rename):
  (:Regulation)-[:HAS_ARTICLE]->(:Article)-[:CONTAINS_RULE]->(:Rule)
  Article props : number, content, reg_name, category
  Rule props    : rule_id, type, action, result, art_ref, reg_name
  Fulltext idx  : article_content_idx, rule_idx
  SQLite file   : ncu_regulations.db
"""

import os
import re
import sqlite3
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

# ========== 0) Initialization ==========
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (
    os.getenv("NEO4J_USER", "neo4j"),
    os.getenv("NEO4J_PASSWORD", "password"),
)


# ========== 1) Regex-based Rule Extraction ==========

def extract_rules_regex(article_number: str, reg_name: str, content: str) -> list[dict[str, str]]:
    """Extract rules from article content using regex patterns only (no LLM)."""
    rules = []
    content_lower = content.lower()
    content_original = content

    # --- Penalty patterns ---
    penalty_pats = [
        (r'(\d+)\s*points?\s*(?:shall be |will be |be )?deduct(?:ed|ion)', 'penalty',
         lambda m, c: (f"deduct {m.group(1)} points", f"{m.group(1)} points deduction")),
        (r'deduct(?:ed|ion)?\s*(?:of\s*)?\s*(\d+)\s*points?', 'penalty',
         lambda m, c: (f"deduct {m.group(1)} points", f"{m.group(1)} points deduction")),
        (r'(?:score|grade|mark)\s*(?:shall be |will be |be )?(?:recorded as |given )?\s*zero', 'penalty',
         lambda m, c: ("violation", "zero score")),
        (r'zero\s*(?:score|grade|mark)', 'penalty',
         lambda m, c: ("violation", "zero score")),
        (r'disciplinary\s*(?:action|measure|procedure)', 'penalty',
         lambda m, c: ("serious violation", "disciplinary action")),
        (r'(?:shall be |will be |be )?dismiss(?:ed)?|expel(?:led)?|expulsion', 'penalty',
         lambda m, c: ("academic failure", "dismissal/expulsion")),
    ]

    # --- Time / duration patterns ---
    time_pats = [
        (r'(\d+)\s*minutes?\s*(?:late|tardy|after\s*(?:the\s*)?(?:exam|test))', 'deadline',
         lambda m, c: ("arriving late", f"{m.group(1)} minutes")),
        (r'(?:late|tardy)\s*(?:for\s*)?(\d+)\s*minutes?', 'deadline',
         lambda m, c: ("arriving late", f"{m.group(1)} minutes")),
        (r'(?:after|within)\s*(\d+)\s*minutes?\s*(?:of|from|after)', 'deadline',
         lambda m, c: ("time requirement", f"{m.group(1)} minutes")),
        (r'(\d+)\s*working\s*days?', 'deadline',
         lambda m, c: ("processing time", f"{m.group(1)} working days")),
        (r'(\d+)\s*(?:academic\s*)?years?(?:\s*(?:of|for|maximum|extension))?', 'duration',
         lambda m, c: ("duration", f"{m.group(1)} years")),
        (r'(\d+)\s*semesters?', 'duration',
         lambda m, c: ("requirement", f"{m.group(1)} semesters")),
    ]

    # --- Fee patterns ---
    fee_pats = [
        (r'(?:NTD|NT\$|TWD)\s*(\d+)', 'fee',
         lambda m, c: ("fee/charge", f"{m.group(1)} NTD")),
        (r'(\d+)\s*(?:NTD|NT\$|TWD)', 'fee',
         lambda m, c: ("fee/charge", f"{m.group(1)} NTD")),
        (r'(?:fee|charge|cost)\s*(?:of\s*)?(?:NTD|NT\$|TWD)?\s*(\d+)', 'fee',
         lambda m, c: ("fee/charge", f"{m.group(1)} NTD")),
    ]

    # --- Requirement patterns ---
    req_pats = [
        (r'(\d+)\s*credits?', 'requirement',
         lambda m, c: ("credit requirement", f"{m.group(1)} credits")),
        (r'passing\s*(?:score|grade|mark)\s*(?:is\s*|of\s*|:?\s*)(\d+)', 'requirement',
         lambda m, c: ("passing score", f"{m.group(1)} points")),
        (r'(\d+)\s*points?\s*(?:to pass|passing|as passing)', 'requirement',
         lambda m, c: ("passing score", f"{m.group(1)} points")),
        (r'(?:more than|exceed(?:ing)?)\s*(?:half|1/2|one.half)', 'condition',
         lambda m, c: ("failing condition", "more than half (1/2) of credits")),
        (r'fail(?:ing|ed)?\s*(?:more than|exceed(?:ing)?)\s*(?:half|1/2)', 'condition',
         lambda m, c: ("failing condition", "failing more than half of credits")),
    ]

    # --- Permission / Prohibition patterns ---
    perm_pats = [
        (r'(?:not allowed|shall not|must not|prohibited|forbidden)\s+(?:to\s+)?(\w+(?:\s+\w+){0,5})', 'prohibition',
         lambda m, c: (f"prohibition: {m.group(1)[:60]}", "not allowed")),
        (r'(?:not|shall not)\s*(?:be\s*)?(?:counted|included|calculated)\s*(?:toward|in|into|as)\s*(\w+(?:\s+\w+){0,4})', 'prohibition',
         lambda m, c: (f"not counted toward {m.group(1)[:40]}", "excluded")),
    ]

    all_patterns = penalty_pats + time_pats + fee_pats + req_pats + perm_pats

    seen = set()
    for pattern, rule_type, extractor in all_patterns:
        for match in re.finditer(pattern, content_lower):
            action, result = extractor(match, content_lower)
            dedup_key = f"{rule_type}|{action[:40]}|{result[:40]}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            start = max(0, match.start() - 60)
            end = min(len(content_original), match.end() + 60)
            context = content_original[start:end].strip()

            rules.append({
                "type": rule_type,
                "action": context[:200],
                "result": result,
            })

    # --- Sentence-level fallback ---
    if len(rules) < 2:
        sentences = re.split(r'[.;。；]', content_original)
        key_indicators = [
            'shall', 'must', 'require', 'prohibit', 'penalt', 'allow',
            'score', 'credit', 'semester', 'year', 'fee', 'deduct',
            'dismiss', 'fail', 'pass', 'exam', 'minutes', 'days',
        ]
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 15:
                continue
            sent_lower = sent.lower()
            if any(kw in sent_lower for kw in key_indicators):
                dedup_key = f"sentence|{sent[:50]}"
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    rules.append({
                        "type": "general",
                        "action": sent[:250],
                        "result": sent[:250],
                    })

    # Fallback: whole content as one rule
    if not rules and len(content) > 10:
        rules.append({
            "type": "general",
            "action": content[:300],
            "result": content[:300],
        })

    return rules


# ========== 2) Graph Building ==========

def build_graph() -> None:
    """Build KG from SQLite into Neo4j using regex extraction (no LLM)."""
    sql_conn = sqlite3.connect("ncu_regulations.db")
    cursor = sql_conn.cursor()
    driver = GraphDatabase.driver(URI, auth=AUTH)

    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

        for idx_name in ["article_content_idx", "rule_idx"]:
            try:
                session.run(f"DROP INDEX {idx_name} IF EXISTS")
            except Exception:
                pass

        # 1) Regulation nodes
        cursor.execute("SELECT reg_id, name, category FROM regulations")
        regulations = cursor.fetchall()
        reg_map: dict[int, tuple[str, str]] = {}

        for reg_id, name, category in regulations:
            reg_map[reg_id] = (name, category)
            session.run(
                "MERGE (r:Regulation {id:$rid}) SET r.name=$name, r.category=$cat",
                rid=reg_id, name=name, cat=category,
            )
        print(f"[build_kg] Created {len(regulations)} Regulation nodes.")

        # 2) Article nodes
        cursor.execute("SELECT reg_id, article_number, content FROM articles")
        articles = cursor.fetchall()

        for reg_id, article_number, content in articles:
            reg_name, reg_category = reg_map.get(reg_id, ("Unknown", "Unknown"))
            session.run(
                """
                MATCH (r:Regulation {id: $rid})
                CREATE (a:Article {
                    number:   $num,
                    content:  $content,
                    reg_name: $reg_name,
                    category: $reg_category
                })
                MERGE (r)-[:HAS_ARTICLE]->(a)
                """,
                rid=reg_id, num=article_number,
                content=content, reg_name=reg_name, reg_category=reg_category,
            )
        print(f"[build_kg] Created {len(articles)} Article nodes.")

        # 3) Article fulltext index
        session.run(
            "CREATE FULLTEXT INDEX article_content_idx IF NOT EXISTS "
            "FOR (a:Article) ON EACH [a.content]"
        )

        # 4) Rule nodes (regex extraction, fast)
        rule_counter = 0
        seen_rules: set[str] = set()

        for reg_id, article_number, content in articles:
            reg_name, _ = reg_map.get(reg_id, ("Unknown", "Unknown"))
            rules = extract_rules_regex(article_number, reg_name, content)

            for rule in rules:
                action = str(rule.get("action", "")).strip()
                result = str(rule.get("result", "")).strip()
                rule_type = str(rule.get("type", "general")).strip()

                if not action and not result:
                    continue

                dedup_key = f"{reg_name}|{article_number}|{action[:60]}|{result[:60]}"
                if dedup_key in seen_rules:
                    continue
                seen_rules.add(dedup_key)

                rule_counter += 1
                rule_id = f"R{rule_counter:04d}"

                session.run(
                    """
                    MATCH (a:Article {number: $art_num, reg_name: $reg_name})
                    CREATE (rule:Rule {
                        rule_id:  $rule_id,
                        type:     $type,
                        action:   $action,
                        result:   $result,
                        art_ref:  $art_ref,
                        reg_name: $reg_name
                    })
                    MERGE (a)-[:CONTAINS_RULE]->(rule)
                    """,
                    art_num=article_number, reg_name=reg_name,
                    rule_id=rule_id, type=rule_type,
                    action=action[:500], result=result[:500],
                    art_ref=article_number,
                )

        print(f"[build_kg] Created {rule_counter} Rule nodes.")

        # 5) Rule fulltext index
        session.run(
            "CREATE FULLTEXT INDEX rule_idx IF NOT EXISTS "
            "FOR (r:Rule) ON EACH [r.action, r.result]"
        )

        # 6) Coverage audit
        coverage = session.run(
            """
            MATCH (a:Article)
            OPTIONAL MATCH (a)-[:CONTAINS_RULE]->(r:Rule)
            WITH a, count(r) AS rule_count
            RETURN count(a) AS total_articles,
                   sum(CASE WHEN rule_count > 0 THEN 1 ELSE 0 END) AS covered_articles,
                   sum(CASE WHEN rule_count = 0 THEN 1 ELSE 0 END) AS uncovered_articles
            """
        ).single()

        total = int((coverage or {}).get("total_articles", 0) or 0)
        covered = int((coverage or {}).get("covered_articles", 0) or 0)
        uncovered = int((coverage or {}).get("uncovered_articles", 0) or 0)
        print(f"[Coverage] covered={covered}/{total}, uncovered={uncovered}")

    driver.close()
    sql_conn.close()
    print("[build_kg] Done!")


if __name__ == "__main__":
    build_graph()
