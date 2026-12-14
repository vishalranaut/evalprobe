# Architecture Overview

```mermaid
flowchart LR
    Cases[EvalCase Suite] --> Runner[Async EvalRunner]
    Runner --> Cache[(SQLite Content-Addressed Cache)]
    Runner --> Provider[Model Provider]
    Runner --> Metrics[Evaluator Plugins]
    Metrics --> Stats[Paired Bootstrap + McNemar]
    Stats --> Gate[CI Regression Gate]
```
