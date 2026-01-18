# LangPlanner: LLM-Based Neuro-Symbolic Planner

A system that translates natural language instructions into formal PDDL plans for robot execution, with semantic verification and Gazebo simulation support.

## 🚀 Features

- **Natural Language to PDDL**: Uses Groq LLM (Llama 3.3 70B) to translate commands like "Put the red block on the blue block"
- **Symbolic Planning**: Fast Downward planner generates optimal action sequences
- **Semantic Verification**: LLM-based checker validates plan correctness with autoregressive re-prompting
- **Gazebo Simulation**: ROS2 package for visualizing and executing plans in simulation

## 📋 Architecture

```
Natural Language Command
        ↓
   LLM Translator
   (Groq API)
        ↓
   PDDL Problem
        ↓
   Fast Downward
   Planner
        ↓
   Action Sequence
        ↓
   Semantic Checker
   (LLM Verification)
        ↓
   Gazebo Executor
   (ROS2 Bridge)
```

## 🛠️ Installation

### Python Package

```bash
cd /media/shibam/Projects/Robotic/LangPlanner

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### ROS2/Gazebo (Optional)

Requires ROS2 Humble and Gazebo Classic.

```bash
cd ros2_ws
colcon build
source install/setup.bash
```

## 🎮 Usage

### Command Line

```bash
# Activate environment
source venv/bin/activate

# Plan a command
python -m langplanner.main plan "Put the red block on the blue block"

# With verbose output
python -m langplanner.main plan "Stack all blocks on blue" --verbose

# Custom blocks
python -m langplanner.main plan "Put A on B" --blocks "a,b,c,d"

# Run demo
python -m langplanner.main demo
```

### Python API

```python
from langplanner.main import LangPlannerPipeline
from langplanner.translator import create_default_world_state

# Create pipeline
pipeline = LangPlannerPipeline()

# Define world state
world = create_default_world_state(['red', 'blue', 'green'])

# Run planning
result = pipeline.run("Put the red block on the blue block", world)

if result.success:
    print("Plan:")
    for step in result.plan:
        print(f"  {step}")
```

### Gazebo Simulation

```bash
# Terminal 1: Launch simulation
ros2 launch langplanner_gazebo blocks_world.launch.py

# Terminal 2: Run action executor
ros2 run langplanner_gazebo action_executor

# Terminal 3: Send command
ros2 topic pub /langplanner/command std_msgs/msg/String "data: 'Put red on blue'"
```

## 📁 Project Structure

```
LangPlanner/
├── .env                      # Groq API key
├── requirements.txt
├── langplanner/
│   ├── __init__.py
│   ├── main.py               # CLI and pipeline
│   ├── translator.py         # NL → PDDL
│   ├── planner.py            # Fast Downward
│   ├── checker.py            # Semantic verifier
│   └── pddl/
│       └── domain.pddl       # Blocks world domain
└── ros2_ws/
    └── src/
        └── langplanner_gazebo/
            ├── package.xml
            ├── setup.py
            ├── launch/
            ├── worlds/
            ├── config/
            └── langplanner_gazebo/
                ├── action_executor.py
                └── block_spawner.py
```

## 🧪 Example Commands

| Command | Generated Plan |
|---------|----------------|
| "Put red on blue" | pickup(red) → stack(red, blue) |
| "Stack all blocks" | pickup(red) → stack(red, blue) → pickup(green) → stack(green, red) |
| "Clear the blue block" | unstack(red, blue) → putdown(red) |

## 🔧 Configuration

### Environment Variables

- `GROQ_API_KEY`: Your Groq API key
- `GROQ_MODEL`: LLM model (default: llama-3.3-70b-versatile)

### PDDL Domain

The blocks world domain supports:
- **Predicates**: `on`, `ontable`, `clear`, `holding`, `handempty`
- **Actions**: `pickup`, `putdown`, `stack`, `unstack`

## 📜 License

MIT License
