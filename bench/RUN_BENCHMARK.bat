@echo off
rem Main setup (= benchmark run 7). Reports go to reports\edpb_summary_main.json
set RUN_TAG=main
set AGENT_LLM=qwen3.5:4b
set AGENT_NO_THINK=1
set AGENT_NUM_CTX=16384
set CHUNK_MIN_CHARS=800
set CHUNK_MAX_CHARS=1600
set RERANK_M=8
set JUDGE_LLM=qwen3.5:4b
set JUDGE_NO_THINK=1
set JUDGE_NUM_CTX=16384
set JUDGE_WORKERS=2
set JUDGE_TIMEOUT=900
set BENCH_RESET_GRAPH=1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_edpb_benchmark.ps1"
