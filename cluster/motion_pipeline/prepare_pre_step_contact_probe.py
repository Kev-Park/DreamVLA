"""Capture native link poses before physics; no control or physics change."""
from .prepare_finger_feedback_synthesis import main

if __name__=='__main__':main('pre_step')
