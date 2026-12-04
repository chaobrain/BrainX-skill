Quickstart
==========

1. Install the skills and CPU runtime
-------------------------------------

Start in a new project directory with Node.js 18 or later, the Codex CLI,
``uv``, and Git on your ``PATH``. The MCP installer uses Git to fetch the
pinned Europe PMC server. Sign in to Codex with ``codex login`` if needed.

.. code-block:: bash

   npx brainx-skill install
   uv venv --python 3.12
   uv pip install --python .venv 'BrainX[cpu]==2026.10.25' 'jax==0.12.0.1'

In the installer, select Codex and the current project. BrainX runs the example
in the project's ``.venv``.

2. Register and configure the reviewer
--------------------------------------

.. code-block:: bash

   npx brainx-skill mcp install
   codex mcp list

Confirm the ``codex``, ``europepmc``, and ``fulltext_resolver`` registrations.
Open ``~/.codex/config.toml`` (or ``config.toml`` in your custom ``CODEX_HOME``).
Keep the installed ``command`` and ``args``. Set the review timeout in the
existing ``[mcp_servers.codex]`` section. For unattended runs such as
``codex exec``, also enable tool approval in that section.

.. code-block:: toml

   tool_timeout_sec = 1800
   default_tools_approval_mode = "approve"

When using a custom ``CODEX_HOME``, include ``"CODEX_HOME"`` in the reviewer's
``env_vars`` list so the reviewer inherits the same login. Start a new Codex
session from the project directory to load the configuration.

3. Prompt
---------

.. container:: prompt-bubble

   Use the project's .venv. Model a thalamic relay neuron and demonstrate post inhibitory rebound bursting by injecting a negative current and then releasing it to zero. Then remove the T-type calcium channel as comparison. Show the effects with graph.

4. Verify the result
--------------------

Open ``report.md``. A completed run records a final report, the ``PASS`` review,
and links to the run data and the comparison figure. If the report is blocked,
read the recorded blocker and resume from ``brainmodeling-memory.md``.

.. raw:: html

   <div class="quickstart-media">
     <video controls autoplay muted loop playsinline preload="metadata" aria-label="BrainX Skill turning a natural-language research request into a simulation and result">
       <source src="_static/video/brainx-skill.mp4" type="video/mp4">
       Your browser does not support embedded MP4 video.
     </video>
   </div>
