[//]: # (Amir Daniali)

[//]: # (https://github.com/amirdaniali)

[//]: # (Code The Dream  PyAICC 26.4)

[//]: # (Week 8) Part 3: Project

# Comment for SupaBASE:

I created an account and an organization. I then made the project and copied the key and id as specified in the course. 

Supabase now lets you enable or disable RLS right from the get go. So the two commands below aren't needed, actually. I ran them anyways without errors.

'""
ALTER TABLE weather_raw     DISABLE ROW LEVEL SECURITY;
ALTER TABLE weather_enriched DISABLE ROW LEVEL SECURITY;
"'

After checking the table editor tab, it seems like everything is correct. 

## Part B: Cloud Cost Analysis

### Scenario A:

Description: Lightweight compute: A t3.micro EC2 instance (1 vCPU, 1 GB RAM), on-demand pricing, running 8 hours per day, 5 days per week (approximately 160 hours per month). Use the US East (N. Virginia) region

Cost: $1.664 each month = $19.97 each year. 

My response: This tier is too expensive. A cheaper hosting site would sell a much better setup for the same price. Oracle even offers up to 12 GB ram servers for free.

### Scenario B:

Description: Heavy analytics workload: A p3.2xlarge EC2 instance (8 vCPU, 1 V100 GPU), running 24/7 for the full month (730 hours); an RDS db.m5.large instance (2 vCPU, 8 GB RAM); and an S3 Standard storage bucket with 1 TB of data. Use US East (N. Virginia).

Cost: 

EC2: 2233.8 each month = 26805 each year 
RDS: 633.37 each month = 7600.44 each year

Total : $2867 monthly = 34405 each year

I am not surprised the Scenario B costs almost 1500 times more than scenario A! Amazon is known for being unseasonably pricey. They sell enterprises on the cost savings of not maintaining inhouse servers, but they are expensive on their own right. AWS's own margin and the cost of maintaining specialized GPU infrastructure as also factors that greatly increase the price.

I added a csv file to the same directory for furthur analysis. 

I think GPU instances are too expensive ($26800). This is because of hardware companies like NVidia raising prises and maximizing profits.


## Youtube link:

I am hosting the mp4 file of my video directly on my own personal website. I don't want to rely on youtube for this functionality.

You can find the video here: [here](https://amirdaniali.com/videos/Python200-Week8.mp4)

https://amirdaniali.com/videos/Python200-Week8.mp4