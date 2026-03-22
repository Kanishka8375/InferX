# Adding New Optimization Strategies to InferX

InferX uses a plugin-style architecture for optimizers. Adding a new strategy takes ~3 hours.

## Step 1: Add to OptimizationStrategy enum

In `src/inferx/core/types.py`:

```python
class OptimizationStrategy(str, Enum):
    # ... existing ...
    MY_NEW_STRATEGY = "my_new_strategy"
```

## Step 2: Create optimizer class

Create `src/inferx/optimizer/my_strategy_optimizer.py`:

```python
from inferx.optimizer.base import BaseOptimizer
from inferx.core.types import ModelArchitecture, OptimizationStrategy, OptimizedModel

class MyStrategyOptimizer(BaseOptimizer):

    @property
    def name(self) -> str:
        return "My Strategy"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.MY_NEW_STRATEGY

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        try:
            import my_library  # Check dependency is installed
        except ImportError:
            return False
        return arch in (ModelArchitecture.CAUSAL_LM,)  # Supported architectures

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        # 1. Load model
        # 2. Apply optimization
        # 3. Save artifacts to output_dir
        # 4. Return OptimizedModel descriptor
        pass

    def load_optimized(self, optimized: OptimizedModel):
        # Load saved artifacts, return (model, tokenizer)
        pass
```

## Step 3: Register in StrategySelector

In `src/inferx/optimizer/strategy_selector.py`:

```python
from inferx.optimizer.my_strategy_optimizer import MyStrategyOptimizer

_ALL_OPTIMIZERS: list[BaseOptimizer] = [
    BitsAndBytesOptimizer(),
    TorchCompileOptimizer(),
    GPTQOptimizer(),
    AWQOptimizer(),
    ONNXOptimizer(),
    MyStrategyOptimizer(),   # Add here — position determines execution order
]
```

## Step 4: Add Docker dependencies

In `src/inferx/containerizer/dockerfile_generator.py`, add to `_STRATEGY_DEPS`:

```python
_STRATEGY_DEPS = {
    # ...
    OptimizationStrategy.MY_NEW_STRATEGY: ["my-library>=1.0"],
}
```

## Step 5: Write tests

Create `tests/test_optimizer/test_my_strategy.py`:

```python
def test_is_compatible_causal_lm(monkeypatch):
    monkeypatch.setattr("inferx.optimizer.my_strategy_optimizer.MyStrategyOptimizer.is_compatible",
                        lambda self, arch, vram: True)
    opt = MyStrategyOptimizer()
    assert opt.is_compatible(ModelArchitecture.CAUSAL_LM, 12)

def test_optimize_saves_artifact(tmp_path):
    # Mock the underlying library, test that output_dir is populated
    pass
```

## Step 6: Add to pyproject.toml

```toml
[project.optional-dependencies]
my_strategy = ["my-library>=1.0"]
```

## Design Principles

- **Always check import at runtime** in `is_compatible()` — missing deps return False, not ImportError
- **Graceful degradation** — if `optimize()` fails, OptimizerEngine catches and continues
- **Same benchmark suite** — every variant gets latency + throughput + accuracy + quality checked
- **VRAM aware** — check VRAM fit in `is_compatible()` or handle OOM in `optimize()`
- **Save artifacts** — even if the optimization is runtime-only (like torch.compile), save a config JSON
