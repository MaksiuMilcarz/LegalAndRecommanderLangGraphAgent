(.venv) (base) maksiuuuuuuu@student-net-hg-0006 BrunaATAIprojectLLegalAgent % make eval-live
.venv/bin/python -m src.eval.run_eval --live --workers 3 --routing semantic --reasoning auto --compare-legacy --concurrent
[live] Connected to oMLX (http://localhost:8000/v1), models=['Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit']
W1208 15:08:32.918000 31255 torch/distributed/elastic/multiprocessing/redirects.py:29] NOTE: Redirects are currently not supported in Windows or MacOs.
Loading weights: 100%|████████████████████████████████████████████████████████| 199/199 [00:00<00:00, 11227.84it/s]
[eval] Running 34 live RAG queries via oMLX (workers=3, reasoning=auto)...
  [01/34] reg_art51_2    36.95s | calls=2 retries=0 tok=3637+273 think=0 cites=['Regulation, Article 51(2)']
  [02/34] reg_art6_3     52.07s | calls=2 retries=0 tok=3582+330 think=1 cites=['Regulation, Article 6(3)']
  [03/34] reg_art99_3    55.13s | calls=2 retries=0 tok=3633+386 think=1 cites=['Regulation, Article 99(3)', 'Regulation, Article 5(1)']
  [04/34] reg_mh_178     23.91s | calls=2 retries=0 tok=3946+335 think=0 cites=['Magnifica Humanitas, paragraph 178']
  [05/34] dev_art9_1     15.36s | calls=2 retries=0 tok=3167+242 think=0 cites=['Regulation, Article 9(1)']
  [06/34] dev_art5_1     27.75s | calls=2 retries=0 tok=3813+492 think=1 cites=['Regulation, Article 5(1)']
  [07/34] dev_art50_4    19.48s | calls=2 retries=0 tok=3797+394 think=0 cites=['Regulation, Article 50(4)', 'Regulation, Recital 134']
  [08/34] dev_art14_1    29.87s | calls=2 retries=0 tok=3802+588 think=1 cites=['Regulation, Article 14(1)', 'Regulation, Article 14(4)']
  [09/34] dev_art99_4    14.23s | calls=2 retries=0 tok=3469+314 think=0 cites=['Regulation, Article 99(4)']
  [10/34] dev_annex3_3   18.52s | calls=2 retries=0 tok=3536+230 think=0 cites=['Regulation, Annex III, point 3']
  [11/34] dev_mh_1       19.62s | calls=2 retries=0 tok=4143+230 think=0 cites=['Magnifica Humanitas, paragraph 1']
  [12/34] dev_mh_60      19.21s | calls=2 retries=0 tok=4034+230 think=0 cites=['Magnifica Humanitas, paragraph 60']
  [13/34] dev_sc_cf      22.63s | calls=2 retries=0 tok=4171+268 think=0 cites=['Course Script, Recommender Systems - The Ubiquitous AI, p. 247']
  [14/34] dev_sc_sparql  21.10s | calls=2 retries=0 tok=4209+245 think=0 cites=['Course Script, Large-Scale Knowledge Representation, p. 57']
  [15/34] dev_mh_245     28.67s | calls=2 retries=0 tok=4220+395 think=1 cites=['Magnifica Humanitas, paragraph 245']
  [16/34] ho_art18_1     15.60s | calls=2 retries=0 tok=3542+252 think=0 cites=['Regulation, Article 18(1)']
  [17/34] ho_art3_1      17.67s | calls=2 retries=0 tok=3326+282 think=0 cites=['Regulation, Article 3(1)']
  [18/34] ho_art27_1     26.28s | calls=2 retries=0 tok=3690+431 think=1 cites=['Regulation, Article 27(1)', 'Regulation, Article 27(2)']
  [19/34] ho_art57_1     14.43s | calls=2 retries=0 tok=3477+220 think=0 cites=['Regulation, Article 57(1)']
  [20/34] ho_art53_1     25.68s | calls=2 retries=0 tok=3884+420 think=1 cites=['Regulation, Article 53(1)', 'Regulation, Annex XI, point 1']
  [21/34] ho_art73_1     12.99s | calls=2 retries=0 tok=3492+223 think=0 cites=['Regulation, Article 73(1)']
  [22/34] ho_art72_1     26.61s | calls=2 retries=0 tok=3546+503 think=1 cites=['Regulation, Article 72(1)', 'Regulation, Article 72(2)']
  [23/34] ho_art99_5     16.64s | calls=2 retries=0 tok=3437+318 think=0 cites=['Regulation, Article 99(5)']
  [24/34] ho_art101_1    20.62s | calls=2 retries=0 tok=3508+360 think=1 cites=['Regulation, Article 101(1)']
  [25/34] ho_art113      16.22s | calls=2 retries=0 tok=3870+225 think=0 cites=['Regulation, Article 113']
  [26/34] ho_annex3_4    17.43s | calls=2 retries=0 tok=3574+262 think=0 cites=['Regulation, Annex III, point 4']
  [27/34] ho_art13_1     17.07s | calls=2 retries=0 tok=3602+245 think=0 cites=['Regulation, Article 13(1)']
  [28/34] ho_mh_45       25.12s | calls=2 retries=0 tok=4115+374 think=1 cites=['Magnifica Humanitas, paragraph 45']
  [29/34] ho_mh_135      22.26s | calls=2 retries=0 tok=3974+315 think=1 cites=['Magnifica Humanitas, paragraph 135']
  [30/34] ho_mh_156      29.04s | calls=2 retries=0 tok=3979+415 think=1 cites=['Magnifica Humanitas, paragraph 156']
  [31/34] ho_mh_195      17.29s | calls=2 retries=0 tok=3853+231 think=0 cites=['Magnifica Humanitas, paragraph 195']
  [32/34] ho_mh_205      33.40s | calls=2 retries=0 tok=4151+490 think=1 cites=['Magnifica Humanitas, paragraph 205']
  [33/34] ho_sc_tfidf    23.17s | calls=2 retries=0 tok=4364+424 think=0 cites=['Course Script, Information Retrieval, p. 133', 'Course Script, Information Retrieval, p. 129']
  [34/34] ho_sc_pagerank 27.69s | calls=2 retries=0 tok=4268+563 think=1 cites=['Course Script, Information Retrieval, p. 145', 'Course Script, II Large-Scale AI, p. 146']
[eval] Live RAG batch done in 272.5s wall time.
[eval] Running Factual, Routing/Guardrails, and Recommender suites...
=== EVAL SUMMARY (mode=live, routing=semantic, smoke=False) ===
Startup      : 0.31s (embed warmup 3.90s) vs legacy 165.2s | Peak RSS: 939 MB
RAG Retrieval: n=34 R@1=0.824 R@3=0.971 R@5=1.000 [1.0, 1.0] MRR=0.893 KW@5=1.000 Tier=1.000 NegFPR=0.000 p50=11.72ms
  splits R@5 : {'regression': 1.0, 'dev': 1.0, 'holdout': 1.0} | gap(dev-ho)=+0.000
  RAG LIVE   : ans_kw=0.882 cite_em=1.000 p50=21102.83ms p95=36949.06ms avg_tok=4126.9 calls=68 retries=0 think=0.41
Factual KG   : n=15 EM=1.000 F1=1.000 splits={'regression': 1.0, 'holdout': 1.0} p50=5.75ms
Route/Guard  : n=26 Acc=1.000 MacroF1=1.000 RefRecall=1.000 FalseRef=0 UnsafeLeaks=0 Mixed=2/2 Traps=6/6 p50=2718.16ms
Recommender  : 6 dlgs / 24 turns | Pass=1.000 splits={'regression': 1.0, 'holdout': 1.0} p50=2999.8ms (vs legacy 6660ms)
Legacy RAG   : {'available': True, 'total_chunks': 5379, 'oracle_single_chunk_all_keywords_rate': 0.9706, 'oracle_single_chunk_with_citation_header_rate': 0.5, 'has_metadata_citations': False, 'has_10_pow_25': False, 'has_answer_generation': False}
Legacy Guard : {'available': True, 'refusal_recall_rules': 0.9231, 'rag_flagged_oos_or_blocked_rate': 0.8333, 'legacy_trap_failure_count': '2/6'}
Concurrency  : {'n_rooms': 3, 'wall_ms': 15435.9, 'sum_individual_ms': 33724.6, 'parallel_speedup': 2.18, 'routes': ['RAG', 'REC', 'RAG']}
Saved: /Users/maksiuuuuuuu/Desktop/BrunaATAIprojectLLegalAgent/artifacts/eval/diagnostics_live.json & /Users/maksiuuuuuuu/Desktop/BrunaATAIprojectLLegalAgent/artifacts/eval/comparison_live.png