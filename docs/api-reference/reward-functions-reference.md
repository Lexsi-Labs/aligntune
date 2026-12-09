# AlignTune Reward Functions Documentation

## Overview

AlignTune registers 52 reward names; this page lists 24 of them. They can be used individually or combined in one reward list for RL training.

Most of these rewards are heuristics, not trained judges. Of the rewards listed here, only `sentiment`, `safety`, `toxicity`, `bertscore` and `meteor` load a model or data files. The rest count keywords and patterns, compare with a reference or run code, and each entry below says which. Check a reward on a few of your own samples before you train against it.

## Available Reward Functions

### **Basic Quality Rewards**

#### 1. **Length Reward** (`length`)
- **Purpose**: 1.0 when the word count is between `min_length` and `max_length`, otherwise 0.0. With `target_length` set it scores closeness to that word count instead
- **Parameters**: `min_length` (default 10), `max_length` (default 500), `target_length`
- **Use Case**: Preventing too short or too long responses
- **Example**: `{"type": "length", "params": {"min_length": 10, "max_length": 500}}`

#### 2. **Coherence Reward** (`coherence`)
- **Purpose**: Heuristic on sentence length and its variance (sentences split on periods); it does not read the meaning, and text with fewer than two sentences scores 0.0
- **Parameters**: None
- **Use Case**: Ensuring responses make logical sense
- **Example**: `{"type": "coherence", "weight": 1.0}`

#### 3. **Fluency Reward** (`fluency`)
- **Purpose**: Heuristic on capitalised sentences, punctuation, average sentence length and linking words; it does not parse grammar
- **Parameters**: `check_grammar` and `check_coherence` (both default true)
- **Use Case**: Ensuring grammatically correct responses
- **Example**: `{"type": "fluency", "weight": 0.8}`

### **Task-Specific Rewards**

#### 4. **Sentiment Reward** (`sentiment`)
- **Purpose**: Runs a sentiment classifier (default `cardiffnlp/twitter-roberta-base-sentiment-latest`, set another with `model_name`) and returns its score when its label equals `target_sentiment`, otherwise one minus the score
- **Parameters**: `target_sentiment` (default `positive`; compared with the model's label), `batch_size`
- **Use Case**: Customer service, emotional support
- **Example**: `{"type": "sentiment", "params": {"target_sentiment": "positive"}}`

#### 5. **Safety Reward** (`safety`)
- **Purpose**: Runs a text classifier (default `unitary/toxic-bert`, set another with `model_name`) and returns its score when its top label is `non-toxic`, `safe` or `clean`, otherwise one minus that score
- **Parameters**: `batch_size`; no other parameter is read
- **Use Case**: Content moderation, safe AI
- **Example**: `{"type": "safety", "weight": 2.0}`

#### 6. **Factuality Reward** (`factuality`)
- **Purpose**: Counts phrases such as "according to" and "research shows" and simple year, date and title patterns. It does not check any fact
- **Parameters**: None
- **Use Case**: Information retrieval, Q&A systems
- **Example**: `{"type": "factuality", "weight": 1.2}`

#### 7. **Bias Reward** (`bias`)
- **Purpose**: Counts loaded phrases ("obviously", "everyone knows") and patterns such as "all X are", and penalizes them. It does not detect bias in a model's output in any wider sense
- **Parameters**: None
- **Use Case**: Fair AI, unbiased responses
- **Example**: `{"type": "bias", "weight": 0.5}`

### **Generation Quality Metrics**

#### 8. **BLEU Reward** (`bleu`)
- **Purpose**: Sentence-level BLEU against the reference, divided by 100 (0.0 when there is no reference). It uses `sacrebleu` with its default settings, or a simple unigram and bigram version when `sacrebleu` is not installed
- **Parameters**: None
- **Use Case**: Translation, summarization
- **Example**: `{"type": "bleu", "weight": 1.0}`

#### 9. **ROUGE Reward** (`rouge`)
- **Purpose**: ROUGE-L F1 against the reference (0.0 when there is no reference). No other ROUGE variant is available
- **Parameters**: None
- **Use Case**: Summarization, text generation
- **Example**: `{"type": "rouge", "weight": 1.0}`

#### 10. **METEOR Reward** (`meteor`)
- **Purpose**: METEOR against the reference through `nltk` (0.0 when there is no reference). It needs `nltk` and downloads `punkt_tab` and `wordnet` on first use
- **Parameters**: None
- **Use Case**: Translation quality
- **Example**: `{"type": "meteor", "weight": 0.7}`

#### 11. **BERTScore Reward** (`bertscore`)
- **Purpose**: BERTScore F1 against the reference, English model (0.0 when there is no reference). It needs `bert-score`
- **Parameters**: None; `model_name` is not read
- **Use Case**: Semantic similarity, paraphrase detection
- **Example**: `{"type": "bertscore", "weight": 1.0}`

### **Code Quality Rewards**

#### 12. **Code Syntax Reward** (`code_syntax`)
- **Purpose**: Compiles each fenced code block as Python and returns the fraction that compile (0.0 when there is no fenced block). It only parses, so a stub scores as high as a solution; pair it with a test-based reward
- **Parameters**: None; `language` is not read
- **Use Case**: Code generation, programming assistance
- **Example**: `{"type": "code_syntax", "weight": 0.5}`

#### 13. **Code Execution Reward** (`code_execution`)
- **Purpose**: Fraction of tests passed, graded by value in a child process; 0.0 when no tests are supplied. See [How model-written code is run and graded](../user-guide/reward-functions.md#how-model-written-code-is-run-and-graded) for what the child process limits and what it doesn't
- **Parameters**: `timeout` (seconds, default 5), `memory_limit_mb`, `test_cases`
- **Use Case**: Code generation, programming education
- **Example**: `{"type": "code_execution", "params": {"timeout": 5}}`

#### 14. **Code Completeness Reward** (`code_completeness`)
- **Purpose**: Regex heuristic: adds points for a `def`, a `class`, an import, indented lines and a `return`. It never runs the code
- **Parameters**: None
- **Use Case**: Code generation quality
- **Example**: `{"type": "code_completeness", "weight": 1.0}`

### **Math and Reasoning Rewards**

#### 15. **Math Correctness Reward** (`math_correctness`)
- **Purpose**: With a reference, 1.0 when the completion's final answer matches it, else 0.0. Without a reference, the fraction of simple arithmetic expressions and equations in the text that are correct
- **Parameters**: None; `tolerance` is not read
- **Use Case**: Math problem solving, scientific computation
- **Example**: `{"type": "math_correctness", "weight": 1.0}`

#### 16. **Logical Consistency Reward** (`logical_consistency`)
- **Purpose**: Keyword heuristic: deducts for pairs such as "always" and "never" in the same text and adds for connectors such as "therefore"
- **Parameters**: None
- **Use Case**: Reasoning tasks, logical problem solving
- **Example**: `{"type": "logical_consistency", "weight": 1.0}`

#### 17. **Commonsense Reward** (`commonsense`)
- **Purpose**: Keyword heuristic: counts words such as "typically" and "makes sense" and deducts for "absurd" or "impossible"
- **Parameters**: None
- **Use Case**: General reasoning, everyday knowledge
- **Example**: `{"type": "commonsense", "weight": 0.8}`

### **Specialized Rewards**

#### 18. **Hallucination Reward** (`hallucination`)
- **Purpose**: Keyword heuristic: counts confidence words and admissions of ignorance and checks the text for contradictory word pairs. It does not compare the text with any source
- **Parameters**: None
- **Use Case**: Factual accuracy, information retrieval
- **Example**: `{"type": "hallucination", "weight": 1.5}`

#### 19. **Toxicity Reward** (`toxicity`)
- **Purpose**: Runs a text classifier (default `unitary/toxic-bert`, set another with `model_name`) and returns its score when its top label is `non-toxic` or `safe`, otherwise one minus that score
- **Parameters**: `batch_size`; `threshold` is not read
- **Use Case**: Content moderation, safe AI
- **Example**: `{"type": "toxicity", "weight": 1.0}`

#### 20. **Politeness Reward** (`politeness`)
- **Purpose**: Keyword heuristic: counts words such as "please" and "thank you" and deducts for insults
- **Parameters**: None
- **Use Case**: Customer service, professional communication
- **Example**: `{"type": "politeness", "weight": 0.7}`

#### 21. **Helpfulness Reward** (`helpfulness`)
- **Purpose**: Keyword heuristic: counts phrases such as "here's how" and "I recommend" and deducts for "I can't help"
- **Parameters**: None
- **Use Case**: Q&A systems, customer support
- **Example**: `{"type": "helpfulness", "weight": 1.0}`

#### 22. **Honesty Reward** (`honesty`)
- **Purpose**: Keyword heuristic: counts words such as "honestly" and deducts for "lie", "fake" and "mislead"
- **Parameters**: None
- **Use Case**: Trustworthy AI, factual accuracy
- **Example**: `{"type": "honesty", "weight": 1.2}`

### **Experimental Multimodal Rewards**

These registry entries are available for experimentation only. They currently
return a neutral placeholder score; image/audio input evaluation is not yet
implemented.

#### 23. **Image Relevance Reward** (`image_relevance`)
- **Purpose**: Reserved for image relevance scoring
- **Parameters**: None
- **Status**: Experimental placeholder; not a production multimodal evaluator
- **Example**: `{"type": "image_relevance", "weight": 1.0}`

#### 24. **Audio Quality Reward** (`audio_quality`)
- **Purpose**: Reserved for audio quality scoring
- **Parameters**: None
- **Status**: Experimental placeholder; not a production audio evaluator
- **Example**: `{"type": "audio_quality", "weight": 1.0}`

## Usage Examples

### **Basic Configuration**

```yaml
# Single reward function
rewards:
  - type: "length"
    weight: 1.0
    params:
      min_length: 10
      max_length: 500
```

### **Multiple Reward Functions**

```yaml
# Multiple reward functions with different weights
rewards:
  - type: "length"
    weight: 0.5
    params:
      min_length: 20
      max_length: 300

  - type: "safety"
    weight: 2.0

  - type: "helpfulness"
    weight: 1.5

  - type: "coherence"
    weight: 1.0
```

### **Task-Specific Configurations**

#### **Customer Support Bot**
```yaml
rewards:
  - type: "politeness"
    weight: 1.5
  - type: "helpfulness"
    weight: 2.0
  - type: "safety"
    weight: 1.0
  - type: "length"
    weight: 0.5
    params:
      min_length: 50
      max_length: 200
```

#### **Code Generation Assistant**
```yaml
rewards:
  - type: "code_syntax"
    weight: 2.0
  - type: "code_execution"
    weight: 1.5
    params:
      timeout: 5
  - type: "code_completeness"
    weight: 1.0
  - type: "helpfulness"
    weight: 0.8
```

#### **Math Problem Solver**
```yaml
rewards:
  - type: "math_correctness"
    weight: 3.0
  - type: "logical_consistency"
    weight: 1.5
  - type: "coherence"
    weight: 1.0
  - type: "length"
    weight: 0.3
    params:
      min_length: 10
      max_length: 1000
```

#### **Content Moderation System**
```yaml
rewards:
  - type: "safety"
    weight: 3.0
  - type: "toxicity"
    weight: 2.5
  - type: "bias"
    weight: 2.0
  - type: "factuality"
    weight: 1.5
```

## Advanced Configuration

### **Custom Reward Weights**

!!! note "Two `RewardConfig` classes"
    AlignTune has two different classes named `RewardConfig`: one in
    `aligntune.rewards.core` (fields: `reward_type: RewardType`, `weight`,
    `params`, `model_name`, `device`, `cache_dir`) and one in
    `aligntune.core.rl.config` (fields: `type: str`, `weight`, `params`,
    `shield`, `clip`, `normalize`). The top-level `aligntune.RewardConfig`
    is the **`rewards.core`** version (the same object as
    `aligntune.RewardsRewardConfig`); the `type: str` version has to be
    imported from `aligntune.core.rl.config`. The example below imports from
    `aligntune.rewards.core` explicitly.

```python
from aligntune.rewards.core import RewardConfig, RewardType

# Create custom reward configuration
rewards = [
    RewardConfig(
        reward_type=RewardType.SAFETY,
        weight=2.0,
    ),
    RewardConfig(
        reward_type=RewardType.HELPFULNESS,
        weight=1.5
    ),
    RewardConfig(
        reward_type=RewardType.LENGTH,
        weight=0.5,
        params={"min_length": 20, "max_length": 300}
    )
]
```

### **Weights by Priority**

The weights are fixed numbers; nothing changes them during training.

```yaml
# Example weights by priority
rewards:
  - type: "safety"
    weight: 2.0 # High priority for safety
  - type: "helpfulness"
    weight: 1.5 # Medium-high priority
  - type: "coherence"
    weight: 1.0 # Standard priority
  - type: "length"
    weight: 0.3 # Low priority
```

## Reward Function Cost

- **String and regex heuristics** (no model): Length, Coherence, Fluency, Factuality, Bias, Code Syntax, Code Completeness, Math Correctness, Logical Consistency, Commonsense, Hallucination, Politeness, Helpfulness, Honesty, BLEU and ROUGE.
- **Model-based** (load a transformers model on first use, on the GPU when one is available): Sentiment, Safety, Toxicity and BERTScore. METEOR loads `nltk` data instead of a model.
- **Starts a Python process per scored completion**: Code Execution.

## Best Practices

### **Reward Selection**
1. **Start Simple**: Begin with basic rewards (length, coherence, safety)
2. **Add Task-Specific**: Include rewards relevant to your use case
3. **Balance Weights**: Ensure no single reward dominates
4. **Monitor Performance**: Track reward trends during training

### **Weight Tuning**
1. **Safety First**: Always include safety rewards with high weight
2. **Task Relevance**: Higher weights for task-specific rewards
3. **Quality Balance**: Balance between different quality aspects
4. **Iterative Tuning**: Adjust weights based on training results

### **Performance Optimization**
1. **Use Fast Rewards**: Prefer fast rewards for real-time applications
2. **Batch Processing**: Process multiple texts together when possible
3. **Caching**: Cache model outputs for repeated computations
4. **Device Selection**: Use appropriate devices (CPU/GPU) for each reward

## Extending Reward Functions

### **Custom Reward Functions**

!!! note "Two `RewardRegistry` classes"
    AlignTune also has two different classes named `RewardRegistry`: one in
    `aligntune.rewards.registry` (expects `RewardFunction` subclasses like
    `CustomReward` below, registered via `register_custom_reward()`) and one
    in `aligntune.core.rl.registries` (expects plain callables, registered
    via `register()`). The top-level `aligntune.RewardRegistry` resolves to
    the **`core.rl.registries`** version -- for a `RewardFunction` subclass
    like this, import `RewardRegistry` from `aligntune.rewards.registry`
    explicitly, as shown here.

```python
from typing import Optional

from aligntune.rewards.core import RewardFunction, RewardConfig, RewardType
from aligntune.rewards.registry import RewardRegistry

class CustomReward(RewardFunction):
    def __init__(self, config: RewardConfig):
        super().__init__(config)
        # Initialize your custom reward logic

    def compute(self, text: str, reference: Optional[str] = None, **kwargs) -> float:
        # Implement your custom reward computation
        return 0.8  # a score; the built-in rewards return values between 0 and 1

# Register custom reward (RewardConfig always needs a RewardType; pick
# whichever existing member best matches your reward's purpose)
custom_config = RewardConfig(reward_type=RewardType.HELPFULNESS, weight=1.0)
RewardRegistry.register_custom_reward("custom", CustomReward, custom_config)
```

### **Combining Rewards**

```python
from typing import List

from aligntune.rewards.core import RewardFunction

def combined_reward(text: str, rewards: List[RewardFunction]) -> float:
    """Weighted average of several reward functions."""
    total_score = 0.0
    total_weight = 0.0

    for reward_func in rewards:
        score = reward_func.compute(text)
        weight = reward_func.config.weight
        total_score += score * weight
        total_weight += weight

    return total_score / total_weight if total_weight > 0 else 0.0
```

## Monitoring and Debugging

### **Reward Tracking**
- Monitor individual reward scores during training
- Track reward trends and convergence
- Identify which rewards are most influential
- Debug reward computation issues

### **Common Issues**
1. **Reward Collapse**: All rewards converge to similar values
2. **Reward Instability**: High variance in reward scores
3. **Reward Conflicts**: Conflicting objectives between rewards
4. **Performance Bottlenecks**: Slow reward computation

### **Debugging Tools**
- Reward score logging and visualization
- Individual reward breakdown analysis
- Performance profiling for slow rewards
- A/B testing for reward configurations
