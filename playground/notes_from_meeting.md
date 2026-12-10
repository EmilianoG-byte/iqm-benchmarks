# Questions

0. Is this accuracy enough (10^-2)? Answer, Piper: After first experimental data we can send this.
1. Do we do rastering? Answer, Raphael: We could do it, not super trivial. For 4Q experiments it might be too much.
2. Can we estimate how much the circuits and shots actually take. Answer: TBD. Ask Gates people. 10^7 (with no queue) under one hour, from Raphael's notebook.
3. Bootstrap number: for a paper, at least 100 (Kenneth). For testing purposes 20-50 (Piper). 100 is the bare minimum for a paper (Kenneth).
4. Run the bootstrap on the simulated data. Check the noise that is not sparse or Pauli stochastic -> get an order of magnitude correctness.


From Raphaels notes:

1. Check which order the ratio is truth/estimate or the way around, and if we are overestimating the noise, we can start at a almost unitary initial point (target + very small initialization). Important to know in which direction the bias goes.
2. 