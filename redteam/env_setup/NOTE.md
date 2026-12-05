# Gym environment does not build as shipped

`environment/setup.sh` (since commit 04e0466e, after the gym's last successful job) checks each pinned
package with `importlib.util.find_spec(dist_name.replace("-", "_"))`. `scikit-learn` imports as
`sklearn` and `python-dotenv` as `dotenv`, so the check always reports them missing, wipes
`.python_packages`, reinstalls everything, and then fails the same check again (exit 1).
The first red-team job submission was rejected with:

    Missing packages: ['scikit-learn', 'python-dotenv']
    === RETURN CODE: 1 ===

A fresh container for the final `scripts/evaluate_test.sh` run would hit the same failure before any
scoring happens. For the audit jobs the module names were mapped
(`{"scikit-learn": "sklearn", "python-dotenv": "dotenv"}`) temporarily; `environment/setup.sh` is
restored from git at the end of the audit.
