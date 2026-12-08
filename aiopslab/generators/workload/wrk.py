# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Interface to the wrk workload generator."""

from kubernetes import client, config
from aiopslab.paths import BASE_DIR
import yaml
import time


class Wrk:
    def __init__(self, rate, dist="norm", connections=2, duration=6, threads=2, latency=True):
        self.rate = rate
        self.dist = dist
        self.connections = connections
        self.duration = duration
        self.threads = threads
        self.latency = latency

        config.load_kube_config()
    
    def create_configmap(self, name, namespace, payload_script_path):
        with open(payload_script_path, "r") as script_file:
            script_content = script_file.read()

        configmap_body = client.V1ConfigMap(
            metadata=client.V1ObjectMeta(name=name),
            data={payload_script_path.name: script_content},
        )

        api_instance = client.CoreV1Api()
        try:
            print(f"Checking for existing ConfigMap '{name}'...")
            api_instance.delete_namespaced_config_map(name=name, namespace=namespace)
            print(f"ConfigMap '{name}' deleted.")
        except client.exceptions.ApiException as e:
            if e.status != 404:
                raise

        print(f"Creating ConfigMap '{name}'...")
        api_instance.create_namespaced_config_map(namespace=namespace, body=configmap_body)
        print(f"ConfigMap '{name}' created successfully.")

    def create_wrk_job(self, job_name, namespace, payload_script, url):
        wrk_job_yaml = BASE_DIR / "generators" / "workload" / "wrk-job-template.yaml"
        with open(wrk_job_yaml, "r") as f:
            job_template = yaml.safe_load(f)

        job_template["metadata"]["name"] = job_name
        container = job_template["spec"]["template"]["spec"]["containers"][0]
        container["args"] = [
            "wrk",
            "-D", self.dist,
            "-t", str(self.threads),
            "-c", str(self.connections),
            "-d", f"{self.duration}s",
            "-L",
            "-s", f"/scripts/{payload_script}",
            url,
            "-R", str(self.rate),
        ]

        if self.latency:
            container["args"].append("--latency")

        job_template["spec"]["template"]["spec"]["volumes"] = [
            {
                "name": "wrk2-scripts",
                "configMap": {"name": "wrk2-payload-script"},
            }
        ]
        job_template["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
            {
                "name": "wrk2-scripts",
                "mountPath": f"/scripts/{payload_script}",
                "subPath": payload_script,
            }
        ]

        api_instance = client.BatchV1Api()
        self.delete_previous_job(api_instance, job_name, namespace)

        response = api_instance.create_namespaced_job(namespace=namespace, body=job_template)
        print(f"Job created: {response.metadata.name}")

        self.wait_for_job(api_instance, job_name, namespace)

    def delete_previous_job(self, api_instance, job_name, namespace):
        """Wait for foreground deletion before reusing the workload job name."""
        try:
            api_instance.delete_namespaced_job(
                name=job_name, namespace=namespace,
                body=client.V1DeleteOptions(propagation_policy="Foreground"),
                _request_timeout=30,
            )
        except client.exceptions.ApiException as exc:
            if exc.status == 404:
                return
            raise

        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                api_instance.read_namespaced_job(name=job_name, namespace=namespace, _request_timeout=30)
            except client.exceptions.ApiException as exc:
                if exc.status == 404:
                    return
                raise
            time.sleep(2)
        raise TimeoutError(f"Previous workload job {namespace}/{job_name} is still being deleted")

    def wait_for_job(self, api_instance, job_name, namespace, timeout=None):
        """Wait for actual completion, with a bound on image pulls and execution."""
        deadline = time.monotonic() + (timeout if timeout is not None else self.duration + 300)
        while time.monotonic() < deadline:
            job = api_instance.read_namespaced_job_status(name=job_name, namespace=namespace)
            if job.status.succeeded:
                print("Job completed successfully.")
                return
            if any(
                condition.type == "Failed" and condition.status == "True"
                for condition in (job.status.conditions or [])
            ):
                raise RuntimeError(
                    f"Workload job {namespace}/{job_name} failed. "
                    f"Inspect: kubectl logs -n {namespace} job/{job_name}"
                )
            time.sleep(5)
        raise TimeoutError(
            f"Workload job {namespace}/{job_name} did not complete before the timeout. "
            f"Inspect: kubectl describe job -n {namespace} {job_name}"
        )

    def start_workload(self, payload_script, url):
        namespace = "default"
        configmap_name = "wrk2-payload-script"

        self.create_configmap(name=configmap_name, namespace=namespace, payload_script_path=payload_script)

        self.create_wrk_job(
            job_name="wrk2-job",
            namespace=namespace,
            payload_script=payload_script.name,
            url=url
        )

