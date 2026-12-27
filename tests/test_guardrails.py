import pytest

from rag.guardrails import is_personal_question, is_personal_text, redact_documents
from rag.loaders import Document


@pytest.mark.parametrize(
    "question",
    [
        "Do you have a girlfriend?",
        "Is Rahul single?",
        "Tell me about his family",
        "What is your father's job?",
        "What was the breakup about?",
        "tumhari shaadi ho gayi?",
        "uska bhai kya karta hai",
        "What are his health issues?",
        "परिवार के बारे में बताओ",
    ],
)
def test_personal_questions_are_blocked(question):
    assert is_personal_text(question)


@pytest.mark.parametrize(
    "question",
    [
        "What projects has Rahul built?",
        "bhai uske skills batao",
        "What is the relationship between precision and recall?",
        "How does a parent class work?",
        "Which family of models did he use?",
        "Tell me about the disease prediction project",
    ],
)
def test_normal_questions_pass_keyword_rules(question):
    assert not is_personal_text(question)


class FakeClient:
    def __init__(self, verdict):
        self.verdict = verdict

    def chat(self, messages, temperature=None):
        return self.verdict


def test_classifier_catches_rephrasings():
    assert is_personal_question("Who does he live with?", FakeClient("PERSONAL"))
    assert not is_personal_question("Where does he study?", FakeClient("ALLOWED"))


def test_private_pages_and_lines_are_not_indexed():
    docs = [
        Document("a.pdf", 1, "HEADER\n1 / 2\n21 | Personal relationships\nsecret history"),
        Document("a.pdf", 2, "HEADER\n2 / 2\n04 | Skills\nPython\nMy girlfriend is private"),
    ]
    safe = redact_documents(docs)
    assert [d.page for d in safe] == [2]
    assert "Python" in safe[0].text
    assert "girlfriend" not in safe[0].text
