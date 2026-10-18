-- A reminder may have more than one durable delivery record over its life
-- (for example, a cancelled delivery retained for audit followed by a later
-- reschedule).  Only one delivery may be active at a time; sent, failed, and
-- cancelled records remain immutable history tied to the same tenant.
ALTER TABLE reminder_deliveries
    DROP CONSTRAINT IF EXISTS reminder_deliveries_tenant_id_reminder_id_key;

CREATE UNIQUE INDEX reminder_deliveries_one_active_per_reminder_idx
    ON reminder_deliveries (tenant_id, reminder_id)
    WHERE status IN ('scheduled', 'queued', 'leased', 'sending');
