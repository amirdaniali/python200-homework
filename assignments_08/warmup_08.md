[//]: # (Amir Daniali)

[//]: # (https://github.com/amirdaniali)

[//]: # (Code The Dream  PyAICC 26.4)

[//]: # (Week 8)

## Part 1: Cloud Concepts

### Question 1

The basic idea is that you rent computing resources and pay for what you use, instead of buying hardware up front. If you own servers you pay a big cost at the start, then you also have to maintain them, replace them when they break, and you're stuck with whatever capacity you bought even when it's sitting idle. With the cloud there's no upfront purchase, and you can use more or less as you need and only get billed for that.

### Question 2

Vertical scaling means making one machine bigger (more CPU, RAM, or a better GPU). Horizontal scaling means adding more machines and splitting the work between them. I'd go vertical for something like training a model on one big dataset, where the job can't easily be split up and just needs a beefier machine. I'd go horizontal for something like a website getting lots of traffic, since you can just add more servers to handle the extra requests.

Scenarios:

1. Viral launch, 1,000 to 100,000 users: horizontal scaling, because you'd add more instances to share the traffic instead of trying to find one machine that can handle 100x the load.
2. Slow model training that needs a faster GPU and more RAM: vertical scaling, since the fix is a bigger machine.
3. Pipeline going from 10 files to 10,000 files that can be split up: horizontal scaling, because the files can be processed in parallel across a bunch of machines.

### Question 3

Classifications:

- **Gmail:** SaaS. You just log in and use it, and Google runs everything.
- **Azure Virtual Machines:** IaaS. You get a raw VM and handle the OS and software yourself.
- **AWS S3:** IaaS. It's basic storage infrastructure that you rent and build on top of (you could argue it's PaaS-ish, but it's really just raw storage).
- **GitHub Codespaces:** PaaS. You get a ready-made dev environment in the cloud and just bring your code, you don't set up the machine.
- **Snowflake:** SaaS. It's a data platform that you log into and use through SQL, and they manage all the infrastructure underneath. You could also call it PaaS.
- **Supabase:** BaaS. It gives you a database, auth, and storage already wired up through an API.

Definitions:

- **IaaS** is where the provider gives you raw computing resources like a VM, storage, or networking. An example is Azure Virtual Machines. As the developer you manage pretty much everything from the OS up: installing software, security updates, configuration, and your code.
- **PaaS** is where the provider handles the infrastructure and you just deploy your code. An example is Azure App Service. You're responsible for your code and its configuration, but not the underlying machine or OS.
- **SaaS** is a finished application that someone else builds and runs. An example is Gmail. You basically only manage your own account and how you use it, and the provider handles everything else.

### Question 4

A managed data platform like Databricks or Snowflake is a layer built on top of the big cloud providers that is set up specifically for data and analytics work. Databricks, for example, runs on AWS, GCP, or Azure and sets up and manages the cloud resources for you. Using AWS or GCP directly means you get the whole toolkit and have to piece together your own stack, which takes a lot more setup and expertise.

What you gain is that it's much faster to get started with big data processing or ML since a lot is already connected for you. What you give up is some flexibility and control, and it can end up costing more.

### Question 5

The cloud probably isn't the right choice when your dataset fits comfortably on one machine and you don't need huge amounts of compute. In that case running things locally is usually faster and cheaper, and it's a good way to build a first prototype before dealing with the cloud learning curve.

## Part 2: Cloud Landscape

### Question 1

- **AWS:** the oldest and biggest, with the broadest set of services. It's used by large enterprises, startups, and nonprofits that have engineering staff.
- **GCP (Google Cloud Platform):** strongest in data and machine learning (BigQuery is a good example). It's popular with teams doing large-scale analytics or ML infrastructure.
- **Microsoft Azure:** dominant in enterprise and government because it works so well with Windows, Active Directory, and Microsoft 365. Lots of big organizations already use it through Microsoft agreements.

### Question 2

1. **Access:** Azure needed organizational setup like joining a tenant and waiting for invitations, so students could get blocked for days. Supabase you can sign up for yourself in a couple of minutes and the free tier covers the whole course.
2. **Pedagogical fit:** Azure Blob Storage just stores files by path, but Supabase stores data in a relational database with rows and columns. That's more useful to learn since working with structured data and SQL comes up in almost every data job.
3. **Pipeline coherence:** the pipeline has a raw stage and an enriched stage, and in Supabase those are just two tables with a clear relationship. That makes it easy to see what's going on and to query either one to check or debug.

Reflection: it seems like the "best" tool depends on the situation and not just on which one is the most powerful or popular. When starting a project I should think about how easy it is to get started, whether it actually fits what I'm trying to do or learn, and how well it fits with the rest of what I'm building, instead of just picking the biggest name.

### Question 3

1. **Storing 10 TB of images and getting them by filename:** object storage. AWS S3 is one option.
2. **GPU training job for four hours, then shut it down:** on-demand compute (a GPU virtual machine, or an ML platform). For example AWS EC2 with a GPU instance, or SageMaker.
3. **Web API that scales up and down with traffic:** serverless compute. AWS Lambda is one option, and Google Cloud Run would work too.
4. **Sending structured data to an LLM and getting text back:** LLM API. Azure OpenAI is one example, or AWS Bedrock.

### Question 4

Project idea: a tool that pulls daily air quality data for my city from a public API, stores it, and then uses an LLM to write a short summary of the trends each week.

Possible stack:

- AWS Lambda to run the script that fetches the data (scheduled with EventBridge)
- Supabase (Postgres) to store the readings in tables
- OpenAI API to generate the weekly summaries

Consolidating on one provider would have some benefits. Everything would be on one bill and one login, permissions and setup would be simpler since the services are made to work together, and I wouldn't have to worry about connecting different platforms or managing keys for each one. It would also probably be easier to find help since I'd only need to learn one ecosystem.

What I'd give up is the freedom to pick the best or cheapest tool for each part. For example Supabase is really easy to set up as a relational database, and I'd lose that if I had to use whatever my one provider offers. I'd also be more locked in, so if that provider raised prices or changed something it would be harder to switch.
