from locust import HttpUser, between, task


class Lab(HttpUser):
    wait_time = between(0.05, 0.1)

    @task
    def score(self):
        self.client.post(
            "/score",
            json=dict(
                recency=4,
                history=250,
                mens=1,
                womens=1,
                newbie=0,
                zip_code="Urban",
                channel="Web",
            ),
        )
