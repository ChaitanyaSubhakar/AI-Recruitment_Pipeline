"""
Generate sample JD and Resume PDFs for testing the recruitment pipeline.
Run this script once to create sample_jd.pdf and sample_resume.pdf.
"""

import os
from fpdf import FPDF  # type: ignore

OUTPUT_DIR = os.path.dirname(__file__)


def create_sample_jd():
    """Generate a sample job description PDF."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, "Senior Python Developer", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.set_font("Helvetica", "", 14)
    pdf.cell(0, 10, "DataVista Analytics - Hyderabad, India", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(10)

    # About
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "About the Company", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "DataVista Analytics is a fast-growing data analytics company based in Hyderabad. "
        "We help enterprises make data-driven decisions through our cutting-edge analytics platform. "
        "Our engineering team builds scalable microservices that process millions of data points daily."
    )
    pdf.ln(5)

    # Role
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "About the Role", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "We are looking for a Senior Python Developer to join our backend engineering team. "
        "You will be responsible for designing and building scalable microservices, "
        "working closely with the data science team, and mentoring junior engineers."
    )
    pdf.ln(5)

    # Required Skills
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Required Skills", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for skill in ["Python (5+ years)", "Django / Flask", "REST API Design",
                   "PostgreSQL", "Docker", "AWS (EC2, S3, Lambda)",
                   "Microservices Architecture", "Git & CI/CD"]:
        pdf.cell(0, 6, f"  - {skill}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Preferred Skills
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Preferred Skills", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for skill in ["Kubernetes", "Kafka / RabbitMQ", "GraphQL",
                   "Redis", "Elasticsearch", "Terraform"]:
        pdf.cell(0, 6, f"  - {skill}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Experience
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Minimum Experience", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, "  5 years in backend/full-stack software development", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Responsibilities
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Key Responsibilities", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for resp in [
        "Design and develop scalable microservices architecture",
        "Build and maintain RESTful APIs for internal and external consumers",
        "Optimize database performance and write efficient queries",
        "Implement CI/CD pipelines and deployment automation",
        "Mentor junior developers and conduct thorough code reviews",
        "Collaborate with data science team on ML model deployment",
        "Ensure high availability and fault tolerance of production systems",
    ]:
        pdf.cell(0, 6, f"  - {resp}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Benefits
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "What We Offer", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for benefit in [
        "Competitive salary (25-40 LPA based on experience)",
        "Flexible work-from-home policy",
        "Health insurance for family",
        "Annual learning budget of INR 1,00,000",
        "Stock options",
    ]:
        pdf.cell(0, 6, f"  - {benefit}", new_x="LMARGIN", new_y="NEXT")

    out_path = os.path.join(OUTPUT_DIR, "sample_jd.pdf")
    pdf.output(out_path)
    print(f"Created: {out_path}")


def create_sample_resume():
    """Generate a sample candidate resume PDF."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(0, 12, "Priya Mehta", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, "priya.mehta@email.com  |  +91-9988776655  |  Hyderabad, India",
             new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.cell(0, 7, "linkedin.com/in/priyamehta  |  github.com/priyamehta",
             new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)

    # Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Professional Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6,
        "Senior Software Engineer with 6 years of experience specializing in backend development "
        "and microservices architecture. Proven track record of building scalable systems handling "
        "millions of requests daily. Strong expertise in Python, Django, and cloud-native technologies. "
        "Passionate about clean code, mentoring, and continuous learning."
    )
    pdf.ln(3)

    # Skills
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Technical Skills", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, "Languages: Python, Java, JavaScript, SQL", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Frameworks: Django, Flask, FastAPI, Spring Boot", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Databases: PostgreSQL, MongoDB, MySQL, Redis", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Cloud & DevOps: AWS (EC2, S3, Lambda, RDS), Docker, Kubernetes, CI/CD",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Tools: Git, Kafka, RabbitMQ, Celery, Nginx, Grafana",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Practices: REST APIs, Microservices, Agile/Scrum, TDD",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Experience
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Work Experience", new_x="LMARGIN", new_y="NEXT")

    # Job 1
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Senior Backend Developer  |  Flipkart  |  2022 - Present",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for item in [
        "Led backend team of 5 engineers building e-commerce pricing microservice",
        "Designed event-driven architecture using Kafka processing 2M events/day",
        "Reduced API latency by 40% through Redis caching and query optimization",
        "Implemented CI/CD pipelines reducing deployment time from 2 hours to 15 minutes",
    ]:
        pdf.cell(0, 6, f"  - {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Job 2
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Software Engineer  |  Amazon India  |  2020 - 2022",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for item in [
        "Built RESTful APIs for Amazon Pay merchant onboarding platform",
        "Developed microservices on AWS Lambda serving 500K daily requests",
        "Mentored 3 junior developers and conducted weekly code reviews",
    ]:
        pdf.cell(0, 6, f"  - {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Job 3
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Junior Developer  |  Zoho Corporation  |  2018 - 2020",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for item in [
        "Developed Django-based CRM modules for Zoho CRM",
        "Built automated testing suite with 90%+ code coverage",
        "Contributed to internal Python developer tooling",
    ]:
        pdf.cell(0, 6, f"  - {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Education
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Education", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 6, "M.Tech Computer Science  |  IIIT Hyderabad  |  2020",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "B.Tech Information Technology  |  NIT Trichy  |  2018  |  CGPA: 8.7/10",
             new_x="LMARGIN", new_y="NEXT")

    out_path = os.path.join(OUTPUT_DIR, "sample_resume.pdf")
    pdf.output(out_path)
    print(f"Created: {out_path}")


if __name__ == "__main__":
    create_sample_jd()
    create_sample_resume()
    print("Sample PDFs generated successfully!")
