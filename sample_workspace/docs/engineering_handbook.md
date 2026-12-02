# Northwind Labs Engineering Handbook

## Working hours and on-call

Core collaboration hours are 10:00 to 15:00 in your local time zone. Outside core hours
you are free to arrange your day. Each engineer joins the on-call rotation after their
first 60 days. An on-call shift lasts one week, Monday 09:00 to Monday 09:00, and pays a
flat stipend of $400 per week. Pages must be acknowledged within 15 minutes.

## Code review

Every change to the main branch needs one approving review. Changes that touch billing,
authentication or data deletion need two approvals, one of them from the owning team.
Reviewers should respond within one business day. Pull requests over 400 changed lines
should be split unless they are generated code.

## Deployments

We deploy to production every weekday at 11:00 and 16:00 UTC. There are no deployments on
Fridays after 16:00 UTC or during company holidays. Hotfixes can ship at any time with
approval from the on-call lead. Every deploy must have a rollback plan written in the PR.

## Incidents

A SEV1 incident is a full outage or data loss. A SEV2 is a major feature broken for many
customers. A SEV3 is a minor bug with a workaround. SEV1 and SEV2 incidents require a
written postmortem within five business days. Postmortems are blameless.
