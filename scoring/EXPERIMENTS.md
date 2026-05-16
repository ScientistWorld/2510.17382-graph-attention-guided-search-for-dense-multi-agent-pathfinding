# Experiment Overview

## lagat_initial_vs_lacam3_initial_dense_warehouse

This experiment tests whether a planner can find shorter initial collision-free paths than a strong search baseline on tightly packed warehouse-style MAPF instances. Both planners receive the same generated maps, starts, goals, time budget, and episode horizon. The benefit metric is normalized sum-of-costs on solved instances; the constraint metric is success rate.

This is a scaled dense-warehouse slice of the paper's Figure 4 initial-solution claim. The paper reports the analogous dense setting at 128 agents and a 30 second planning limit; the current scored reproduction uses 8 generated warehouse instances with 80 agents, dataset seed 42, a 10 second planning limit, and a 768-step episode horizon.
