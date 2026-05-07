# 🚦 Intelligent Traffic Management System using Q-Learning

## 📌 Project Overview
This project focuses on the simulation and optimization of urban traffic flow at a road intersection using **Reinforcement Learning (Q-Learning)**.

The main objective is to reduce vehicle waiting time and improve traffic efficiency by allowing an intelligent agent to dynamically control traffic lights based on the environment state.

---

## 🎯 Objectives
- Model a realistic traffic intersection environment
- Implement a reinforcement learning agent (Q-Learning)
- Optimize traffic light decision-making
- Compare intelligent control vs fixed-time control
- Analyze system performance through metrics

---

## 🧠 Methodology
The system is based on **Q-Learning**, a reinforcement learning algorithm where:
- The agent observes the **state** of the intersection (traffic density, queues, etc.)
- It chooses an **action** (change or keep traffic light phase)
- It receives a **reward** based on traffic efficiency
- It updates its Q-table to improve future decisions

---

## 🛠️ Technologies Used
- Python 🐍
- NumPy
- Matplotlib
- Object-Oriented Programming (OOP)
- Reinforcement Learning (Q-Learning)

---

## 🚗 System Features
- Traffic intersection simulation
- Reinforcement learning agent (Q-learning)
- Fixed-time baseline comparison
- Real-time visualization of traffic flow
- Performance evaluation (waiting time, congestion reduction)

---

## 📊 Performance Metrics
The system evaluates:
- Average waiting time per vehicle
- Total queue length
- Traffic throughput
- Comparison between RL vs fixed timing system

---

## 📁 Project Structure
Traffic_Project/
│
├── main.py # Main execution file (simulation)
├── simulation.py # Traffic environment (intersection logic)
├── agent.py # Q-Learning agent implementation
├── evaluate.py # Performance evaluation & comparison
└── README.md # Project documentation

## 📊 Results

The performance of the Q-Learning-based traffic control system was evaluated against a fixed-time baseline approach.

### Key Findings:
- Significant reduction in average vehicle waiting time
- Improved traffic flow efficiency
- Progressive learning behavior of the agent

### Reward Evolution:
The agent shows a continuous improvement in cumulative reward over training episodes.

### Waiting Time:
The system reduces congestion progressively as learning advances.

### Comparison:
Q-Learning outperforms the fixed-time system in terms of traffic efficiency and responsiveness to dynamic conditions.
