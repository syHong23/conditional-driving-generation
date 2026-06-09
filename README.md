# Reactive World Model: Conditional Driving Scene Generation

A conditional generative model that produces different driving futures depending on ego-vehicle control inputs (steering, speed, action). This is the core capability of a **reactive world model**: the same scene context yields different futures based on what action the agent takes.

## Motivation

Static video generation models cannot serve as world models for autonomous driving because they do not respond to agent actions. This project implements the key missing component: **reactivity** — the ability to generate temporally coherent video that changes in response to control inputs on-the-fly.

## Architecture

```
Context Frames (B, T, 1, H, W)   +   Control Inputs (steering, speed, action)
        ↓ ConvEncoder                         ↓ ControlEncoder (MLP + ActionEmbedding)
   Frame Latents (B, T, D)         Control Latents (B, T, D_ctrl)
                    ↓ Fusion (concat + linear)
              Fused Latents (B, T, D)
                    ↓ Causal Transformer
              Predicted Latents (B, T, D)
                    ↓ ConvDecoder
           Predicted Frames (B, T, 1, H, W)
```

## Control Interface

| Action   | Effect on generated scene              |
|----------|----------------------------------------|
| STRAIGHT | Scene scrolls forward at constant speed |
| LEFT     | Road shifts right (ego turns left)      |
| RIGHT    | Road shifts left (ego turns right)      |
| BRAKE    | Scene scrolls slowly, vehicles approach |

## Key Capability: Reactive Rollout

```python
# Same context, different futures depending on action
future_straight = model.react(context, "STRAIGHT", n_future=4)
future_left     = model.react(context, "LEFT",     n_future=4)
future_right    = model.react(context, "RIGHT",    n_future=4)
future_brake    = model.react(context, "BRAKE",    n_future=4)
```

## Usage

```bash
pip install torch torchvision matplotlib numpy
python conditional_world_model.py
```

Outputs saved to `outputs/`:
- `conditional_wm.pt` — trained model weights
- `reactive_generation.png` — side-by-side comparison of futures under different actions

## Extensions

- Add lane-change and obstacle-avoidance scenarios
- Replace synthetic data with nuScenes multi-camera sequences
- Integrate with a driving policy for closed-loop evaluation
- Scale to diffusion-based decoder for photorealistic output (see Project 1)

## References

- Ha & Schmidhuber, *World Models*, NeurIPS 2018
- Hu et al., *GAIA-1: A Generative World Model for Autonomous Driving*, 2023
- Bruce et al., *Genie: Generative Interactive Environments*, NeurIPS 2024
- Wang et al., *DriveDreamer: Towards Real-world-driven World Models*, 2024

## Interactive Demo

An interactive demo of this model is available at:
[reactive-driving-world-model](https://github.com/syHong23/reactive-driving-world-model)

Run the demo locally:
```bash
git clone https://github.com/syHong23/reactive-driving-world-model
cd reactive-driving-world-model/reactive_driving_demo/reactive_driving_demo
pip install -r requirements.txt
python app.py
```
