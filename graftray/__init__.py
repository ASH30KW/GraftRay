"""GraftRay: physically based mesh insertion into Gaussian Splatting scenes via path tracing.

Subpackages
    graftray.io          PLY / camera / light-file I/O
    graftray.materials   virtual views, RGB<->X prior, back-projection of materials and normals onto Gaussians
    graftray.lights      emitter initialisation from marked regions, radiance estimation from basis renders
    graftray.tracer      Gaussian-aware path tracer (Warp and OptiX backends), video / sweep renderer
    graftray.composite   mesh loading and placement, differential compositing
    graftray.bench       insertion benchmark (Mitsuba GT tours, scoring)
"""
__version__ = "0.1.0"
