namespace OscFormats.Native
{
  using OscFormats.Model;
  using System;
  using System.Collections.Generic;
  using System.IO;
  using System.Linq;

  // 0107fp/v2 хранит выборки сразу за сигнатурой, а самодостаточный заголовок — в конце файла
  internal static class BreslerFpReader
  {
    private static string Clean(string value) => value.Replace(',', '.').Replace('\r', ' ').Replace('\n', ' ');

    private static void Skip(BinaryReader reader, long count)
    {
      if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position) throw new InvalidDataException();
      reader.BaseStream.Position += count;
    }

    private static int Count(BinaryReader reader)
    {
      int value = reader.ReadInt32();
      if (value < 0 || value > reader.BaseStream.Length - reader.BaseStream.Position) throw new InvalidDataException();
      return value;
    }

    private static byte[] Bytes(BinaryReader reader, int count)
    {
      if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position) throw new InvalidDataException();
      return reader.ReadBytes(count);
    }

    private static string RawText(BinaryReader reader) =>
      System.Text.Encoding.GetEncoding(1251).GetString(Bytes(reader, reader.ReadByte())).Trim();

    private static string Text(BinaryReader reader) => Clean(RawText(reader));

    private static double Real(BinaryReader reader)
    {
      float value = reader.ReadSingle();
      if (float.IsNaN(value) || float.IsInfinity(value)) throw new InvalidDataException();
      return value;
    }

    private static void FirmwareString(BinaryReader reader)
    {
      // Длина строки прошивки записана 7-битным целым, текст для импорта не требуется
      uint length = 0;
      for (int shift = 0; shift <= 28; shift += 7)
      {
        byte value = reader.ReadByte();
        if (shift == 28 && value > 7) throw new InvalidDataException();
        length |= (uint)(value & 127) << shift;
        if ((value & 128) == 0) { Skip(reader, length); return; }
      }
      throw new InvalidDataException();
    }

    private static int MaskBytes(int count) => checked((count + 31) / 32 * 4);
    private static int PackedBytes(int count) => checked((count + 7) / 8);

    private static List<string> Digitals(BinaryReader reader, int count, bool physical, out int[] registered)
    {
      registered = Array.Empty<int>();
      var names = new List<string>();
      if (count == 0) return names;
      byte[] flags = Bytes(reader, MaskBytes(count));
      Skip(reader, flags.Length);
      registered = Enumerable.Range(0, count).Where(i => (flags[i / 8] & (1 << (i % 8))) != 0).ToArray();
      for (int i = 0; i < count; i++)
      {
        names.Add(RawText(reader));
        Text(reader);
        if (physical) Skip(reader, 4);
      }
      return names;
    }

    private static void ReservedBlocks(BinaryReader reader, bool relative, int headerOffset)
    {
      int count = Count(reader);
      // Значение >= 1000 в штатном парсере обозначает отсутствие таблицы блоков
      if (count == 0 || count >= 1000) return;
      reader.ReadUInt32();
      for (int i = 0; i < count; i++)
      {
        reader.ReadUInt32();
        uint offset = reader.ReadUInt32();
        long target = relative ? reader.BaseStream.Position + offset : (long)offset - headerOffset;
        // Дополнительные уставки не меняют физические входы, но указатель обязан оставаться внутри заголовка
        Skip(reader, target - reader.BaseStream.Position);
      }
    }

    internal static OscillogramData Read(byte[] bytes)
    {
      if (bytes.Length < 140) throw new InvalidDataException();
      uint pointer = BitConverter.ToUInt32(bytes, bytes.Length - 4);
      if (pointer < 4 || pointer > bytes.Length - 140) throw new InvalidDataException();
      int headerOffset = (int)pointer;
      for (int i = 0; i < 4; i++) if (bytes[headerOffset + i] != bytes[i]) throw new InvalidDataException();
      if (bytes[headerOffset + 7] != 2) throw new NotSupportedException();
      try
      {
        // Отдельный поток не позволяет ошибочным длинам заголовка читать выборки или конечный указатель
        using (var stream = new MemoryStream(bytes, headerOffset, bytes.Length - headerOffset - 4))
        using (var reader = new BinaryReader(stream))
        {
          Skip(reader, 24);
          byte[] date = Bytes(reader, 6);
          var start = new DateTime(2000 + date[5], date[4], date[3], date[2], date[1], date[0], reader.ReadUInt16() % 1000);
          uint rate = reader.ReadUInt32();
          int samples = reader.ReadInt32();
          uint trigger = reader.ReadUInt32();
          if (rate == 0 || samples <= 0) throw new InvalidDataException();
          Skip(reader, 16);
          int adcBits = reader.ReadInt32();
          if (adcBits < 2 || adcBits > 16) throw new NotSupportedException();
          double adc = Math.Pow(2, adcBits - 1) - 1;
          Skip(reader, 24);
          int na = Count(reader), nd = Count(reader), nr = Count(reader), nl = Count(reader);
          int starts = Count(reader);
          if (starts == 0 || na + nd == 0) throw new InvalidDataException();
          int bays = Count(reader), lines = Count(reader), dg = Count(reader), ag = Count(reader), virtuals = Count(reader);
          Skip(reader, 4);
          FirmwareString(reader);
          string device = Text(reader);
          Text(reader);
          string station = Text(reader);
          Skip(reader, 4);
          for (int i = 1; i < starts; i++)
          {
            int group = reader.ReadInt32();
            Skip(reader, 8);
            Text(reader); Text(reader);
            if (group == 0 || group == 7)
            {
              Skip(reader, 12);
              Text(reader); Text(reader);
            }
          }
          Skip(reader, 4 + MaskBytes(na));
          var analogs = new List<AnalogChannel>();
          for (int i = 0; i < na; i++)
          {
            string name = Text(reader);
            Text(reader);
            string primary = Text(reader), secondary = Text(reader);
            double max = Real(reader), offset = Real(reader), ratio = Real(reader);
            Real(reader);
            int type = reader.ReadInt32();
            if (type < 0 || type > 2) throw new NotSupportedException();
            if (ratio <= 0) throw new InvalidDataException();
            double primaryOffset = 0;
            if (type == 2)
            {
              max /= Math.Sqrt(2);
              Real(reader);
              double sensorMax = Real(reader);
              Real(reader);
              primaryOffset = Real(reader) - ratio * sensorMax;
            }
            string unit = secondary.Length > 0 && primary.Contains(secondary) ? secondary : primary;
            if (unit.Length == 0) unit = type == 0 ? "V" : type == 1 ? "A" : "mA";
            analogs.Add(new AnalogChannel(i + 1, name, "", "", unit, max / adc * Math.Sqrt(2) * ratio,
              offset * ratio + primaryOffset, 0, short.MinValue, short.MaxValue, ratio, 1, type != 2 && ratio == 1 ? SignalType.Secondary : SignalType.Primary));
          }
          Skip(reader, 4);
          var digitalNames = Digitals(reader, nd, true, out int[] indices);
          Skip(reader, 4);
          Digitals(reader, nr, false, out _);
          Skip(reader, 4);
          Digitals(reader, nl, false, out _);
          Skip(reader, 4);
          string[] phases = { "A", "B", "C", "N" };
          for (int i = 0; i < bays; i++)
          {
            string name = Text(reader);
            Text(reader);
            Skip(reader, 12);
            for (int p = 0; p < 4; p++)
            {
              int group = reader.ReadInt32(), index = reader.ReadInt32();
              if (group == 0 && index >= 0 && index < na && analogs[index].Phase == "")
              {
                var channel = analogs[index];
                analogs[index] = new AnalogChannel(channel.Number, channel.Name, phases[p], name, channel.Unit,
                  channel.A, channel.B, channel.Skew, channel.Min, channel.Max, channel.Primary, channel.Secondary, channel.SignalType);
              }
            }
          }
          Skip(reader, 4);
          for (int i = 0; i < lines; i++) { Text(reader); Text(reader); Skip(reader, 16); }
          Skip(reader, 4);
          for (int i = 0; i < dg; i++) { Text(reader); Text(reader); Skip(reader, 4); }
          Skip(reader, 4);
          int virtualBytes = 0;
          for (int i = 0; i < virtuals; i++)
          {
            reader.ReadInt32();
            int type = reader.ReadInt32();
            if (type < 0 || type > 2) throw new NotSupportedException();
            virtualBytes = checked(virtualBytes + (type == 2 ? 8 : type == 1 ? 4 : 2));
            Skip(reader, 28);
            Text(reader); Text(reader); Text(reader); Text(reader);
          }
          Skip(reader, 4);
          for (int i = 0; i < ag; i++) { Text(reader); Text(reader); Text(reader); Skip(reader, 12); }
          ReservedBlocks(reader, true, headerOffset);
          Skip(reader, (long)MaskBytes(starts) * 2 + (long)ag * 2);
          ReservedBlocks(reader, false, headerOffset);
          Skip(reader, 4);
          Skip(reader, Count(reader));

          // В fp/v2 каждый дискретный блок упакован отдельно; регистрация влияет на экспорт, а не на шаг записи
          int stride = checked(na * 2 + PackedBytes(nd) + PackedBytes(nr) + PackedBytes(nl) + PackedBytes(checked(dg * 3)) + virtualBytes + ag * 8);
          if (4L + (long)stride * samples != headerOffset) throw new InvalidDataException();
          float[][] analog = Enumerable.Range(0, na).Select(_ => new float[samples]).ToArray();
          bool[][] digital = indices.Select(_ => new bool[samples]).ToArray();
          for (int s = 0, pos = 4; s < samples; s++, pos += stride)
          {
            for (int c = 0; c < na; c++) analog[c][s] = (short)(bytes[pos + c * 2] | bytes[pos + c * 2 + 1] << 8);
            int ds = pos + na * 2;
            for (int c = 0; c < indices.Length; c++) digital[c][s] = (bytes[ds + indices[c] / 8] & (1 << indices[c] % 8)) != 0;
          }
          var cfg = new ConfigurationHandler
          {
            StationName = station,
            DeviceId = device,
            Version = ComtradeVersion.V1999,
            AnalogChannels = analogs,
            DiscreteChannels = indices.Select((index, number) => new DiscreteChannel(number + 1, digitalNames[index], "", "", false)).ToList(),
            SampleRates = new List<SampleRate> { new SampleRate(rate, samples) },
            Frequency = 50,
            StartTime = start,
            TriggerTime = start.AddSeconds(trigger / (double)rate),
            DataFileType = DataFileType.BINARY,
            TimeMultiplicationFactor = 1
          };
          return NativeSampleBuilder.Create(cfg, analog, digital);
        }
      }
      catch (EndOfStreamException ex) { throw new InvalidDataException(null, ex); }
      catch (ArgumentOutOfRangeException ex) { throw new InvalidDataException(null, ex); }
      catch (OverflowException ex) { throw new InvalidDataException(null, ex); }
    }
  }
}
