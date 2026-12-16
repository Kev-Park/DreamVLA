# Cluster execution

Use a GPU allocation with graphics/Vulkan support for Isaac rendering. A
compute-only allocation or MIG slice may not provide those capabilities.
Follow the site's scheduler and resource-allocation policies.

On systems whose host userland does not meet the glibc requirement, run the
managed environments inside a compatible container with NVIDIA driver libraries
and Vulkan configuration available. Keep environments, editable source trees,
asset/model caches, and output locations visible inside the container.

The shell and batch files in this directory are site-specific deployment
templates. Configure their paths, container image, allocation options, and
network/proxy settings for your site before use. They do not replace the
[installation guide](../../docs/ENVIRONMENTS.md) or automatically provide the
current simulator environment.

Compute nodes need access to external model metadata and Isaac's asset service,
or a site-supported cache/network route. Keep credentials out of batch scripts.
Place large environments and data on appropriate project/scratch storage.
