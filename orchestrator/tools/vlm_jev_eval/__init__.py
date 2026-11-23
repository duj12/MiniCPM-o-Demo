"""八字段测评：多数据集套件 + Qwen3-Omni vs Omni+OneJev。

入口：

    python -m orchestrator.tools.vlm_jev_eval.run_eval   --help
    python -m orchestrator.tools.vlm_jev_eval.report     --help
    python -m orchestrator.tools.vlm_jev_eval.datasets.manual --help
    bash orchestrator/tools/vlm_jev_eval/fetch_datasets.sh

设计口径：**按槽位分工**。每个数据集只对它真能给出真值的槽位打分，
数据集之间不汇总成一个总分（样本定义不同）。
详见 ``orchestrator/docs/VLM-Jev_八字段测评数据集落地执行计划.md``。
"""
__all__ = ["mapping", "metrics", "arms", "run_eval", "report"]
