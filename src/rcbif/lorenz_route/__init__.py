"""The Lorenz route along rho, read the same way whatever is observed: what Fig. 1 (x, y, z observed) and Fig. 3 (x alone)
share.

names        the names of the fixed points: the origin, C+- ("mirror pair": by the C+- of a target where it is known, by
             geometry along the gain), on the z axis, other
separatrix   Sparrow's separatrix method: the two branches of the origin's unstable manifold at a point
point        one point of a sweep: a model or the target read by rcbif.multistart.measure_point, the same way for every model,
             and the reading as a row
train_point  the training-point model as both groups hand it to a sweep
pred_point   one prediction point: where Newton starts from, and the line (two training-point models mixed along rho)
events       the events of a sweep (pitchfork, Hopf, homoclinic explosion, chaos), read off its rows
tables       the tables a sweep and a seed study write
run          what the runs of both groups share: the box a model is held to, the configuration of one seed of a seed study,
             the printout of a sweep's events
"""
