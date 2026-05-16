# Experiment Overview

## lagat_vs_lacam3_dense_warehouse

This experiment tests whether a planner can find shorter collision-free paths than a strong search baseline on tightly packed warehouse-style MAPF instances. Both planners receive the same generated maps, starts, goals, time budget, and episode horizon. The benefit metric is normalized sum-of-costs on solved instances; the constraint metric is success rate.
