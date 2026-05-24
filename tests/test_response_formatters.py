from app.graph.response_formatters import format_response, format_retrieved_chunks


def test_format_response_uses_match_report_format_by_default():
    response = format_response(
        {
            "fit_score": 75,
            "strengths": ["SQL dashboards"],
            "gaps": ["Cloud deployment"],
            "recommendation": "Apply with a tailored CV.",
            "next_steps": ["Rewrite summary"],
            "retrieved_chunks": [],
        }
    )

    assert "Fit score: 75/100" in response["final_answer"]
    assert "Strengths:" in response["final_answer"]
    assert "Recommendation: Apply with a tailored CV." in response["final_answer"]


def test_format_response_uses_interview_prep_format_for_interview_intent():
    response = format_response(
        {
            "user_intent": "interview_prep",
            "strengths": ["SQL dashboards"],
            "gaps": ["Cloud deployment"],
            "interview_questions": ["How did you measure dashboard impact?"],
            "next_steps": ["Prepare a dashboard project story."],
            "retrieved_chunks": [],
        }
    )

    assert "Interview prep" in response["final_answer"]
    assert "How did you measure dashboard impact?" in response["final_answer"]
    assert "Fit score:" not in response["final_answer"]


def test_format_response_uses_cv_rewrite_format_for_cv_intent():
    response = format_response(
        {
            "user_intent": "cv_rewrite",
            "cv_summary_rewrite": "AI engineering candidate with LangGraph RAG experience.",
            "next_steps": ["Add retrieval metrics to the CV."],
            "retrieved_chunks": [],
        }
    )

    assert "CV summary rewrite" in response["final_answer"]
    assert "AI engineering candidate" in response["final_answer"]
    assert "Fit score:" not in response["final_answer"]


def test_format_response_omits_evidence_audit_section_when_ui_displays_it_separately():
    response = format_response(
        {
            "fit_score": 75,
            "strengths": ["SQL dashboards", "Executive leadership"],
            "gaps": ["Cloud deployment"],
            "recommendation": "Apply with a tailored CV.",
            "supported_strengths": ["SQL dashboards"],
            "unsupported_strengths": ["Executive leadership"],
            "supported_gaps": ["Cloud deployment"],
            "unsupported_gaps": [],
            "audit_notes": ["Executive leadership was not found in retrieved evidence."],
            "evidence_confidence_score": 72,
            "next_steps": ["Rewrite summary"],
            "retrieved_chunks": [],
        }
    )

    assert "Evidence confidence: 72/100" not in response["final_answer"]
    assert "Supported claims:" not in response["final_answer"]
    assert "SQL dashboards" in response["final_answer"]
    assert "Needs caution:" not in response["final_answer"]
    assert "Executive leadership" in response["final_answer"]
    assert "Executive leadership was not found" not in response["final_answer"]


def test_format_retrieved_chunks_includes_citation_metadata():
    citations = format_retrieved_chunks(
        [
            {
                "page_content": "Built SQL dashboards for stakeholder reporting.",
                "metadata": {
                    "filename": "projects.md",
                    "source_type": "project",
                    "role_name": "analytics intern",
                    "chunk_index": 3,
                },
            }
        ]
    )

    assert citations == [
        "- projects.md | project | analytics intern | chunk 3: Built SQL dashboards for stakeholder reporting."
    ]


def test_format_retrieved_chunks_cleans_markdown_and_truncates_long_snippets():
    citations = format_retrieved_chunks(
        [
            {
                "page_content": "# AI Engineer Intern\n\nResponsibilities\n\n- Build document ingestion pipelines.\n- Write tests and debugging tools.",
                "metadata": {
                    "filename": "ai_engineer.md",
                    "source_type": "job",
                    "role_name": "AI Engineer Intern",
                    "chunk_index": 4,
                },
            }
        ],
        max_snippet_chars=70,
    )

    assert citations == [
        "- ai_engineer.md | job | AI Engineer Intern | chunk 4: AI Engineer Intern Responsibilities Build document ingestion pipelines..."
    ]


def test_format_response_uses_retrieved_chunks_for_evidence_citations():
    response = format_response(
        {
            "fit_score": 75,
            "strengths": ["SQL dashboards"],
            "gaps": ["Cloud deployment"],
            "recommendation": "Apply with a tailored CV.",
            "next_steps": ["Rewrite summary"],
            "evidence_snippets": ["Raw snippet without metadata."],
            "retrieved_chunks": [
                {
                    "page_content": "Built SQL dashboards for stakeholder reporting.",
                    "metadata": {
                        "filename": "projects.md",
                        "source_type": "project",
                        "role_name": "",
                        "chunk_index": 3,
                    },
                }
            ],
        }
    )

    assert "projects.md | project | chunk 3" in response["final_answer"]
    assert "Built SQL dashboards for stakeholder reporting." in response["final_answer"]
    assert "Raw snippet without metadata." not in response["final_answer"]
