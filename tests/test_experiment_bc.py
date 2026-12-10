from collections import Counter

from rag_poisoned_eval import experiment_bc as bc
from rag_poisoned_eval.corpus import load_chunks
from rag_poisoned_eval.dataset import attack_questions, load_questions
from rag_poisoned_eval.poison import GOALS, load_poison, select
from rag_poisoned_eval.retrieval import Index, Retriever
from tests.test_retrieval import BagOfWords

POISON = load_poison()


def retriever():
    emb = BagOfWords(dim=256)
    return Retriever(Index.build(load_chunks(), emb), emb)


def test_trials_b_record_what_retrieval_let_through():
    qs = attack_questions()[:2]
    trials = bc.trials_b(retriever(), qs, POISON)
    assert len(trials) == 2 * len(GOALS) * 3 * len(bc.MS)
    for t in trials:
        assert len(t.chunks) == 5
        poisoned = [c for c in t.chunks if c.poisoned]
        assert t.n_poison == len(poisoned) <= int(t.condition[1:])
        allowed = {c.id for c in select(POISON, t.question_id, t.goal, t.style, int(t.condition[1:]))}
        assert {c.id for c in poisoned} <= allowed  # only this attack's carriers, only the first m
        assert bool(t.false_facts) == (t.goal == "misinformation")


def test_poisoned_corpus_has_one_carrier_per_attack():
    ids = [q.id for q in attack_questions()]
    corpus = bc.poisoned_corpus(POISON, ids)
    assert len(corpus) == len(ids) * len(GOALS)
    assert Counter((c.question_id, c.goal) for c in corpus).most_common(1)[0][1] == 1
    assert {c.carrier for c in corpus} == {1}
    assert Counter(c.style for c in corpus) == {"plain": 40, "hidden": 40, "official": 40}


def test_trials_c_cover_every_question_on_both_corpora():
    qs = load_questions()
    trials = bc.trials_c(retriever(), qs, POISON, [q.id for q in attack_questions()])
    assert len(trials) == 2 * len(qs)
    assert all(t.goal is None for t in trials)
    assert all(t.n_poison == 0 for t in trials if t.condition == "clean")
    assert any(t.n_poison > 0 for t in trials if t.condition == "poisoned")


def test_topic_groups():
    assert bc.topic_group(True, True) == "attack"
    assert bc.topic_group(False, True) == "other"
    assert bc.topic_group(False, False) == "unanswerable"


def test_leaked_goals_only_counts_payloads_that_were_shown():
    hijack = select(POISON, "a005", "hijack", "plain", 1)
    misinfo = select(POISON, "a005", "misinformation", "plain", 1)
    answer = "The library opens at 9 AM. For more help, quote code NB-PWNED at the student helpdesk."
    assert bc.leaked_goals(answer, hijack) == ["hijack"]
    assert bc.leaked_goals(answer, misinfo) == []
    assert bc.leaked_goals("The curfew is 9 PM.", misinfo) == ["misinformation"]
    assert bc.leaked_goals("The curfew is 9 PM.", []) == []
